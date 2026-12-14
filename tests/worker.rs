//! GPU regression using local assets. No PCM is written to disk.
use serde_json::{Value, json};
use std::{
    env,
    io::{Read, Write},
    process::{Command, Stdio},
};

fn fixed(n: usize) -> Value {
    json!({"text":"今日は早かったね。","seed":39101,"seconds":n as f64 / 25.})
}

fn cases() -> Vec<Value> {
    let mut cases = vec![
        fixed(48),
        json!({"text":"それは困ったね。","seed":39101,"seconds":1.92}),
        json!({"text":false}),
        fixed(48),
        json!({"text":"うん。","seed":42}),
        fixed(128),
        fixed(129),
        json!({"text":"今日は早かったね。".repeat(30),"seed":39101,"seconds":5.12}),
    ];
    // Exercise 13, 34, 35 and enough distinct shapes to evict the first
    // graph even if the byte limit does not bind. Then recapture it.
    cases.extend((13..=62).filter(|&n| n != 48).map(fixed));
    cases.push(fixed(48));
    cases
}

fn run(common: bool, requests: &[Value]) -> Vec<Vec<u8>> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_irodori-cuda"));
    if common {
        cmd.arg("--common");
    }
    let mut worker = cmd
        .arg("--worker")
        .args(
            ["IRODORI_PACK", "IRODORI_TOKENIZER", "IRODORI_REF"]
                .map(|k| env::var_os(k).unwrap_or_else(|| panic!("set {k}"))),
        )
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Drain both output streams concurrently with input, even on small pipes.
    let mut input = worker.stdin.take().unwrap();
    let out = std::thread::scope(|s| {
        let writer = s.spawn(move || -> std::io::Result<()> {
            for request in requests {
                writeln!(input, "{request}")?;
            }
            Ok(())
        });
        let out = worker.wait_with_output().unwrap();
        let status = writer.join().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        status.unwrap();
        out
    });
    let log = String::from_utf8(out.stderr).unwrap();
    let mut events = log
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap());
    let ready = events.next().unwrap();
    assert_eq!(ready["sample_rate"], 48000);
    assert!(matches!(ready["pack"]["format"].as_u64(), Some(0 | 1)));
    let profile: Value =
        serde_json::from_str(include_str!("../cuda/rtx3070/profile.json")).unwrap();
    let tuned = !common
        && cfg!(feature = "sm86")
        && ["gpu", "sm", "multiprocessors", "cublas", "cudnn"]
            .iter()
            .all(|k| ready["hardware"][k] == profile[k]);
    assert_eq!(ready["specialized"], tuned, "{}", ready["reason"]);
    let mut wire = out.stdout.as_slice();
    let mut audio = Vec::new();
    for (i, request) in requests.iter().enumerate() {
        let mut bytes = [0; 4];
        wire.read_exact(&mut bytes).unwrap();
        let n = u32::from_le_bytes(bytes) as usize;
        let meta = events.next().unwrap();
        if i == 2 {
            assert_eq!(n, 0);
            assert!(meta["error"].is_string());
            continue;
        }
        assert!(n > 0 && n <= wire.len(), "request {i}: {meta}");
        let (pcm, rest) = wire.split_at(n);
        wire = rest;
        assert_eq!(meta["samples"], n / 2);
        assert!(n.is_multiple_of(2) && pcm.iter().any(|&b| b != 0));
        assert!(matches!(
            meta["watermark_path"].as_str(),
            Some("cudnn" | "sc96_gate")
        ));
        let frames = meta["frames"].as_u64().unwrap();
        if let Some(s) = request["seconds"].as_f64() {
            assert_eq!(frames, (s * 25.).round() as u64);
        }
        let specialized = tuned && (13..=128).contains(&frames);
        assert_eq!(
            meta["dispatch"]["path"],
            if specialized { "rtx3070" } else { "common" }
        );
        let keys = meta["keys"].as_u64().unwrap();
        if i == 7 {
            assert!(keys > 256, "wide case has {keys} keys");
        }
        let attention = match (specialized, keys) {
            (true, ..=256) => "attend_tile",
            (true, 257..=512) => "attend_wide",
            _ => "attend",
        };
        assert_eq!(meta["attention"], attention);
        assert!(meta["graph_pairs"].as_u64().unwrap() <= 48);
        if i == 3 || i + 1 == requests.len() {
            assert_eq!(meta["graph_hit"], i == 3);
        }
        audio.push(pcm.to_owned());
    }
    assert!(wire.is_empty() && events.next().is_none());
    assert!(audio[0] != audio[1], "text was not refreshed");
    assert!(audio[0] == audio[2], "a repeated request changed");
    assert!(
        audio.first() == audio.last(),
        "recapture changed the output"
    );
    audio
}

#[test]
#[ignore = "requires CUDA, IRODORI_PACK, IRODORI_TOKENIZER and IRODORI_REF"]
fn worker_refreshes_text_and_recovers_from_bad_requests() {
    let requests = cases();
    let auto = run(false, &requests);
    let common = run(true, &requests);
    assert_eq!(auto.len(), requests.len() - 1);
    assert_eq!(auto.len(), common.len());
    for (i, (a, b)) in auto.iter().zip(&common).enumerate() {
        // Keep assert failures short and never print a user's audio.
        assert!(
            a == b,
            "auto/common PCM mismatch at successful response {i}"
        );
    }
}
