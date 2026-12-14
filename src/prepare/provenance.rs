//! One JSON value in the safetensors string map. A single key also keeps the
//! serialized header deterministic across independent runs of the converter.
use crate::tuned::Hardware;
use anyhow::{Context, Result, ensure};
use safetensors::SafeTensors;
use serde_json::{Value, json};
use std::collections::HashMap;

const KEY: &str = "irodori_cuda";
const VERSION: u64 = 1;
const EARLY_PROJECTIONS: usize = 20 * 12 * 2 * 3;

fn inputs() -> Value {
    let hashes: serde_json::Map<_, _> = include_str!("../../tools/inputs.sha256")
        .lines()
        .map(|line| {
            let (digest, name) = line.split_once("  ").unwrap();
            (name.to_string(), json!(digest))
        })
        .collect();
    Value::Object(hashes)
}

pub(super) fn create(hw: &Hardware, lt_version: usize, lt_calls: usize) -> HashMap<String, String> {
    let info = json!({
        "format": VERSION, "converter": env!("CARGO_PKG_VERSION"),
        "inputs_sha256": inputs(), "gpu": hw.gpu, "sm": hw.sm,
        "cublas": hw.cublas, "cublaslt": lt_version,
        "mods3": {"cublaslt": lt_calls, "fallback": EARLY_PROJECTIONS - lt_calls}
    });
    HashMap::from([(KEY.into(), info.to_string())])
}

// The converter's hardware is diagnostic only. The runtime selects kernels
// using the machine actually running inference.
pub(super) fn read(bytes: &[u8]) -> Result<Value> {
    let (_, header) = SafeTensors::read_metadata(bytes)?;
    let Some(raw) = header.metadata().as_ref().and_then(|m| m.get(KEY)) else {
        return Ok(json!({"format":0}));
    };
    ensure!(raw.len() <= 4096, "oversized pack metadata");
    let info: Value = serde_json::from_str(raw).context("invalid pack metadata")?;
    ensure!(
        info["format"] == VERSION,
        "unsupported pack format, prepare a new model directory"
    );
    ensure!(
        info["inputs_sha256"] == inputs(),
        "pack input digest list differs from this release"
    );
    let count = |key: &str| info["mods3"][key].as_u64();
    ensure!(
        info["converter"].is_string()
            && info["gpu"].is_string()
            && ["sm", "cublas", "cublaslt"]
                .iter()
                .all(|k| info[k].is_u64())
            && count("cublaslt")
                .zip(count("fallback"))
                .and_then(|(a, b)| a.checked_add(b))
                == Some(EARLY_PROJECTIONS as u64),
        "incomplete pack metadata"
    );
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{
        Dtype,
        tensor::{TensorView, serialize},
    };

    fn header(meta: Option<HashMap<String, String>>) -> Vec<u8> {
        let t = TensorView::new(Dtype::I8, vec![1], &[1]).unwrap();
        serialize([("x", t)], meta).unwrap()
    }
    #[test]
    fn legacy_and_conversion_paths() {
        assert_eq!(read(&header(None)).unwrap(), json!({"format":0}));
        let hw = Hardware {
            gpu: "example".into(),
            sm: 86,
            sm_count: 46,
            cublas: 120804,
            driver: 0,
            cudnn: 0,
            jit: false,
        };
        for n in [0, 1, EARLY_PROJECTIONS] {
            let bytes = header(Some(create(&hw, 120804, n)));
            assert_eq!(bytes, header(Some(create(&hw, 120804, n))));
            let meta = read(&bytes).unwrap();
            assert_eq!(meta["mods3"]["fallback"], EARLY_PROJECTIONS - n);
            assert_eq!(meta["inputs_sha256"].as_object().unwrap().len(), 6);
        }
    }
    #[test]
    fn invalid_or_future_header_is_not_legacy() {
        for raw in [
            "{",
            "{}",
            r#"{"format":0}"#,
            r#"{"format":2}"#,
            r#"{"format":1,"inputs_sha256":{}}"#,
        ] {
            let data = header(Some(HashMap::from([(KEY.to_owned(), raw.into())])));
            assert!(read(&data).is_err());
        }
    }
}
