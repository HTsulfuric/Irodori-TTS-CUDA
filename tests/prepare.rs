//! Error paths require neither weights nor a GPU. No network in these tests.
use std::{fs, path::Path, process::Command};

fn offline_failure(dir: &Path, reason: &str) {
    let out = Command::new(env!("CARGO_BIN_EXE_irodori-cuda"))
        .args(["prepare", "--offline"])
        .arg(dir)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("HF_HUB_CACHE", dir.with_extension("empty-hub"))
        .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        .output()
        .unwrap();
    assert!(!out.status.success());
    let msg = String::from_utf8(out.stderr).unwrap();
    assert!(msg.contains(reason), "{msg}");
    assert!(out.stdout.is_empty());
}

#[test]
fn offline_setup_rejects_missing_truncated_and_bad_cached_inputs() {
    let dir = std::env::temp_dir().join(format!(
        "irodori-offline-{:016x}",
        getrandom::u64().unwrap()
    ));
    offline_failure(&dir, "missing in offline mode");
    assert!(!dir.exists());
    fs::create_dir(&dir).unwrap();
    offline_failure(&dir, "missing in offline mode");
    let model = dir.join("model.safetensors");
    fs::write(&model, b"partial").unwrap();
    offline_failure(&dir, "unexpected size");
    let pack = dir.join("pack.safetensors");
    fs::write(&pack, b"bad header").unwrap();
    offline_failure(&dir, "invalid cached pack");
    assert_eq!(fs::read(&model).unwrap(), b"partial");
    assert_eq!(fs::read(&pack).unwrap(), b"bad header");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn hub_offline_env_also_blocks_a_download_on_cache_miss() {
    let dir = std::env::temp_dir().join(format!("irodori-hub-{:016x}", getrandom::u64().unwrap()));
    let out = Command::new(env!("CARGO_BIN_EXE_irodori-cuda"))
        .arg("download")
        .arg(&dir)
        .env("HF_HUB_CACHE", dir.join("empty-hub"))
        .env("HF_HUB_OFFLINE", "1")
        .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("missing in offline mode"));
    assert!(!dir.exists());
}
