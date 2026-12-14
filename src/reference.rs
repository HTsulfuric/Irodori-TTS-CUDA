//! Resolve a single WAV or a v5 reference manifest. All paths in a manifest
//! belong to one fixed speaker. Never request file paths over the worker pipe.
use crate::{gpu::Gpu, input};
use anyhow::{Context, Result, ensure};
use safetensors::{Dtype, SafeTensors};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const CHANNELS: usize = 32;
const PATCH: usize = 4;
const MAX_FRAMES: usize = 120 * 25; // v5-Small ref_max_seconds, at 48 kHz / 1920.

pub enum Sources {
    Wavs(Vec<PathBuf>),
    Latents(Vec<PathBuf>),
}

impl Sources {
    pub fn parse(path: &Path) -> Result<Self> {
        if !path
            .extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("json"))
        {
            return Ok(Self::Wavs(vec![path.into()]));
        }
        let f = std::fs::File::open(path).context("cannot open reference manifest")?;
        ensure!(
            f.metadata()?.len() <= 1024 * 1024,
            "reference manifest too large"
        );
        Self::manifest(
            serde_json::from_reader(f)?,
            path.parent().unwrap_or(Path::new(".")),
        )
    }
    fn manifest(v: Value, dir: &Path) -> Result<Self> {
        let obj = v.as_object().context("expected reference JSON object")?;
        ensure!(
            obj.keys()
                .all(|k| matches!(k.as_str(), "ref_wavs" | "ref_latents" | "num_steps")),
            "unsupported reference manifest field"
        );
        ensure!(
            obj.get("num_steps").is_none_or(|n| n.as_u64() == Some(40)),
            "only RF40 is supported"
        );
        let from_wav = obj.contains_key("ref_wavs");
        ensure!(
            from_wav != obj.contains_key("ref_latents"),
            "provide exactly one of ref_wavs or ref_latents"
        );
        let list = v[if from_wav { "ref_wavs" } else { "ref_latents" }]
            .as_array()
            .context("expected list of reference paths")?;
        ensure!(
            (1..=MAX_FRAMES).contains(&list.len()),
            "invalid reference count"
        );
        let paths = list
            .iter()
            .map(|v| {
                let path = v
                    .as_str()
                    .filter(|s| !s.trim().is_empty())
                    .context("empty reference path")?;
                Ok(dir.join(path))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(if from_wav {
            Self::Wavs(paths)
        } else {
            Self::Latents(paths)
        })
    }
    pub fn encode(&self, g: &Gpu) -> Result<Combined> {
        let (files, wavs) = match self {
            Self::Wavs(paths) => (paths, true),
            Self::Latents(paths) => (paths, false),
        };
        let mut result = Combined::default();
        ensure!(!files.is_empty(), "at least one reference required");
        for (i, path) in files.iter().enumerate() {
            let x = if wavs {
                input::reference(g, path)
            } else {
                load_latent(path)
            }
            .with_context(|| format!("reference {} failed", i + 1))?;
            result
                .append(&x)
                .with_context(|| format!("reference {} rejected", i + 1))?;
        }
        Ok(result)
    }
}
// Safe, data-only alternative to loading a Python pickle from Rust.
fn load_latent(path: &Path) -> Result<Vec<f32>> {
    ensure!(
        path.extension().is_some_and(|v| v == "safetensors"),
        "use an F32 latent.safetensors file, convert trusted .pt inputs first"
    );
    ensure!(
        std::fs::metadata(path)?.len() <= 1024 * 1024,
        "reference latent file too large"
    );
    let raw = std::fs::read(path)?;
    let pack = SafeTensors::deserialize(&raw)?;
    let x = pack.tensor("latent")?;
    ensure!(
        x.dtype() == Dtype::F32 && matches!(x.shape(), [_, CHANNELS]),
        "expected F32 latent [T,32]"
    );
    Ok(x.data()
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

#[derive(Default)]
pub struct Combined {
    pub values: Vec<f32>,
    lengths: Vec<usize>,
}
impl Combined {
    fn append(&mut self, z: &[f32]) -> Result<()> {
        ensure!(
            !z.is_empty() && z.len().is_multiple_of(CHANNELS) && z.iter().all(|x| x.is_finite()),
            "invalid latent"
        );
        let n = z.len() / CHANNELS;
        ensure!(
            self.values.len() / CHANNELS + n <= MAX_FRAMES,
            "references exceed the 3000-frame limit; no clips were truncated"
        );
        // Join on the time axis before any 4-frame speaker patch padding.
        self.values.extend_from_slice(z);
        self.lengths.push(n);
        Ok(())
    }
    pub fn info(&self) -> Value {
        let n = self.values.len() / CHANNELS;
        json!({"clips":self.lengths.len(),"frames_per_clip":self.lengths,"frames":n,"speaker_tokens":n.div_ceil(PATCH)+1})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn join_before_patching() {
        let mut z = Combined::default();
        for (i, n) in [76, 141, 118, 99, 73, 209].into_iter().enumerate() {
            z.append(&vec![i as f32; n * CHANNELS]).unwrap();
        }
        assert_eq!(z.values.len(), 716 * 32);
        assert_eq!(z.info()["speaker_tokens"], 180);
        assert_eq!(z.values[216 * 32], 1.);
        assert_eq!(z.values[217 * 32], 2.);
    }
    #[test]
    fn do_not_drop_a_tail() {
        let mut z = Combined::default();
        assert!(z.append(&[f32::NAN; 32]).is_err());
        assert!(z.append(&[]).is_err());
        assert!(z.append(&[0.; 31]).is_err());
        z.append(&vec![1.; 3000 * 32]).unwrap();
        assert!(z.append(&[1.; 32]).is_err());
        assert_eq!(z.info()["frames"], 3000);
    }
    #[test]
    fn manifest_paths_and_validation() {
        let dir = Path::new("/root/refs");
        let Sources::Wavs(paths) = Sources::manifest(
            json!({"num_steps":40,"ref_wavs":["b.wav","/test/a.wav","b.wav"]}),
            dir,
        )
        .unwrap() else {
            panic!()
        };
        assert_eq!(
            paths,
            ["/root/refs/b.wav", "/test/a.wav", "/root/refs/b.wav"].map(PathBuf::from)
        );
        for bad in [
            json!({}),
            json!({"ref_wavs":[]}),
            json!({"ref_wavs":[""]}),
            json!({"ref_wavs":["a"],"ref_latents":["b"]}),
            json!({"ref_wavs":["a"],"num_steps":4}),
            json!({"ref_wavs":[1]}),
        ] {
            assert!(Sources::manifest(bad, dir).is_err());
        }
    }
}
