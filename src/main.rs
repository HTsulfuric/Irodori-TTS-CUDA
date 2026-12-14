use anyhow::{Context, Result, bail, ensure};
use irodori_cuda::{Mode, Session};
use serde_json::{Value, json};
use std::{
    fs::OpenOptions,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};

const USAGE: &str = "irodori-cuda download DIR
irodori-cuda prepare [--offline] DIR
irodori-cuda [OPTIONS] --models DIR [--offline] REF TEXT [SEED] OUTPUT.pcm
irodori-cuda [OPTIONS] --worker --models DIR [--offline] REF
irodori-cuda [--common | --common-ptx | --profile FILE] [--seconds SEC] PACK TOKENIZER REF TEXT [SEED] OUTPUT.pcm
irodori-cuda [--common | --common-ptx | --profile FILE] --worker PACK TOKENIZER REF
REF: 48 kHz mono PCM16/24 WAV or JSON with ordered ref_wavs or ref_latents (.safetensors).";
const MAX_LINE: usize = 65536;

fn random_seed() -> Result<u64> {
    getrandom::u64()
        .map(|s| s >> 1)
        .map_err(|e| anyhow::anyhow!("cannot draw seed: {e}"))
}
fn request(model: &mut Session, line: &[u8]) -> Result<(Vec<u8>, Value)> {
    let obj: Value = serde_json::from_slice(line)?;
    let fields = obj.as_object().context("expected JSON object")?;
    ensure!(
        fields
            .keys()
            .all(|k| matches!(k.as_str(), "text" | "seconds" | "id" | "seed")),
        "unknown field"
    );
    let text = obj["text"].as_str().context("expected text string")?;
    let seed = if obj["seed"].is_null() {
        random_seed()?
    } else {
        obj["seed"]
            .as_u64()
            .context("expected unsigned integer seed")?
    };
    let seconds = if obj["seconds"].is_null() {
        None
    } else {
        Some(
            obj["seconds"]
                .as_f64()
                .context("expected seconds as a number")?,
        )
    };
    let mut speech = model.speak(text, seed, seconds)?;
    if let Some(id) = fields.get("id") {
        speech.diagnostics["id"] = id.clone();
    }
    Ok((speech.pcm, speech.diagnostics))
}

// Drain an oversized request up to LF so the following frame stays aligned.
// Keep at most MAX_LINE+1 bytes even if a caller omits the newline.
fn read_line(r: &mut impl BufRead, line: &mut Vec<u8>) -> io::Result<bool> {
    line.clear();
    loop {
        let data = r.fill_buf()?;
        if data.is_empty() {
            return Ok(!line.is_empty());
        }
        let end = data.iter().position(|c| *c == b'\n');
        let len = end.unwrap_or(data.len());
        line.extend_from_slice(&data[..len.min(MAX_LINE + 1 - line.len())]);
        r.consume(len + usize::from(end.is_some()));
        if end.is_some() {
            return Ok(true);
        }
    }
}
// Keep the protocol discriminator first for line-oriented clients.
fn wire_json(mut meta: Value) -> String {
    for key in ["ready_s", "pcm_ms"] {
        if let Some(value) = meta.as_object_mut().unwrap().remove(key) {
            let rest = meta.to_string();
            debug_assert!(value.is_number() && rest.len() > 2);
            return format!("{{\"{key}\":{value},{}", &rest[1..]);
        }
    }
    meta.to_string()
}

fn worker(mut model: Session, start: Instant) -> Result<()> {
    let mut ready = model.info();
    ready["ready_s"] = json!(start.elapsed().as_secs_f64());
    eprintln!("{}", wire_json(ready));
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut line = Vec::new();
    while read_line(&mut input, &mut line)? {
        if line.len() <= MAX_LINE && line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let result = if line.len() > MAX_LINE {
            Err(anyhow::anyhow!("request exceeds 64 KiB"))
        } else {
            request(&mut model, &line)
        };
        let (pcm, meta) = match result {
            Ok(ok) => ok,
            Err(e) => {
                let mut diagnostic = json!({"error": e.to_string()});
                if let Some(oom) = e.downcast_ref::<irodori_cuda::OutOfMemory>() {
                    diagnostic["error_code"] = json!("gpu_out_of_memory");
                    diagnostic["requested_bytes"] = json!(oom.bytes);
                }
                (Vec::new(), diagnostic)
            }
        };
        output.write_all(&u32::try_from(pcm.len())?.to_le_bytes())?;
        output.write_all(&pcm)?;
        output.flush()?;
        eprintln!("{}", wire_json(meta));
    }
    Ok(())
}

fn main() -> Result<()> {
    let start = Instant::now();
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut a = args.as_slice();
    if let [cmd, dir] = a
        && cmd == "download"
    {
        return irodori_cuda::prepare::download(Path::new(dir));
    }
    if let [cmd, rest @ ..] = a
        && cmd == "prepare"
        && rest.len() <= 2
    {
        let (dir, offline) = match rest {
            [dir] if !dir.starts_with("--") => (dir, false),
            [flag, dir] if flag == "--offline" => (dir, true),
            _ => bail!("{USAGE}"),
        };
        let (pack, tok) = irodori_cuda::prepare::prepare(Path::new(dir), offline)?;
        eprintln!(
            "{}",
            json!({"pack":pack,"tokenizer":tok,"ready_s":start.elapsed().as_secs_f64()})
        );
        return Ok(());
    }
    let mut dir = None;
    let mut offline = false;
    let mut mode = Mode::Auto;
    let mut persistent = false;
    let mut seconds = None;
    while let Some(flag) = a.first().filter(|v| v.starts_with("--")) {
        a = &a[1..];
        match flag.as_str() {
            "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--models" if dir.is_none() => {
                dir = Some(Path::new(a.first().context(USAGE)?));
                a = &a[1..];
            }
            "--offline" if !offline => offline = true,
            "--worker" if !persistent => persistent = true,
            "--common" if matches!(mode, Mode::Auto) => mode = Mode::Common,
            "--common-ptx" if matches!(mode, Mode::Auto) => mode = Mode::CommonPtx,
            "--profile" if matches!(mode, Mode::Auto) => {
                mode = Mode::Profile(Path::new(a.first().context(USAGE)?));
                a = &a[1..];
            }
            "--seconds" if seconds.is_none() => {
                seconds = Some(a.first().context(USAGE)?.parse::<f64>()?);
                a = &a[1..];
            }
            "--" => break,
            _ => bail!("{USAGE}"),
        }
    }
    ensure!(!offline || dir.is_some(), "{USAGE}");
    let n = a
        .len()
        .checked_sub(if dir.is_some() { 0 } else { 2 })
        .context(USAGE)?;
    ensure!(
        if persistent {
            n == 1 && seconds.is_none()
        } else {
            matches!(n, 3 | 4)
        },
        "{USAGE}"
    );
    let (pack, tok) = if let Some(dir) = dir {
        irodori_cuda::prepare::prepare(dir, offline)?
    } else {
        let paths = (a[0].clone().into(), a[1].clone().into());
        a = &a[2..];
        paths
    };
    let mut model = Session::open_with(&pack, &tok, Path::new(&a[0]), mode)?;
    if persistent {
        return worker(model, start);
    }
    let seed = if a.len() == 4 {
        a[2].parse()?
    } else {
        random_seed()?
    };
    let speech = model.speak(&a[1], seed, seconds)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(a.last().unwrap())?;
    file.write_all(&speech.pcm)?;
    eprintln!("{}", speech.diagnostics);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn protocol_discriminators() {
        for key in ["ready_s", "pcm_ms", "error"] {
            let obj = json!({(key):0.25,"a":"hello"});
            let mut expected = obj.clone();
            if key == "error" {
                expected = json!({"error":"bad request"});
            }
            let raw = wire_json(expected.clone());
            assert!(raw.starts_with(&format!("{{\"{key}\"")));
            assert_eq!(serde_json::from_str::<Value>(&raw).unwrap(), expected);
        }
    }
    #[test]
    fn framing() {
        let mut data = vec![b'x'; MAX_LINE * 2];
        data.extend_from_slice(b"\n\nnext\r\nlast");
        let mut r = io::BufReader::with_capacity(3, &data[..]);
        let mut line = vec![];
        assert!(read_line(&mut r, &mut line).unwrap());
        assert_eq!(line.len(), MAX_LINE + 1);
        for expected in ["", "next\r", "last"] {
            assert!(read_line(&mut r, &mut line).unwrap());
            assert_eq!(line, expected.as_bytes());
        }
        assert!(!read_line(&mut r, &mut line).unwrap());
    }
}
