//! Build a local RF40 pack from pinned public assets. No reference audio is needed.
mod assets;
mod bias;
mod provenance;
mod schedule;
use crate::{Mode, gpu::Gpu};
use anyhow::{Context, Result, ensure};
use half::bf16;
use safetensors::{
    Dtype, SafeTensors,
    tensor::{TensorView, serialize_to_file},
};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

type Pack = HashMap<String, Vec<u8>>;
type Spec = (&'static str, Vec<usize>, Dtype);
fn schema() -> Result<Vec<Spec>> {
    include_str!("../../schema.txt")
        .lines()
        .map(|line| {
            let (name, rest) = line.split_once(' ').context("bad schema key")?;
            let (dims, dtype) = rest.rsplit_once(' ').context("bad schema dtype")?;
            let ty = match dtype {
                "F32" => Dtype::F32,
                "BF16" => Dtype::BF16,
                "I8" => Dtype::I8,
                _ => anyhow::bail!("unknown dtype"),
            };
            Ok((name, serde_json::from_str(dims)?, ty))
        })
        .collect()
}
// Validate the full contract before any GPU allocation. Only touch the
// safetensors header here, keeping the 1.51 GiB payload out of dispatch checks.
pub(crate) struct CheckedPack<'a> {
    pub tensors: Vec<(&'static str, TensorView<'a>)>,
    pub info: serde_json::Value,
}
pub(crate) fn checked_tensors(bytes: &[u8]) -> Result<CheckedPack<'_>> {
    let info = provenance::read(bytes)?;
    let pack = SafeTensors::deserialize(bytes)?;
    let tensors = schema()?
        .into_iter()
        .map(|(key, expected, ty)| {
            let t = pack.tensor(key).with_context(|| key.to_owned())?;
            ensure!(
                t.shape() == expected && t.dtype() == ty,
                "wrong shape or precision for {key}"
            );
            Ok((key, t))
        })
        .collect::<Result<_>>()?;
    Ok(CheckedPack { tensors, info })
}
fn cast_bf16(data: &[u8]) -> Vec<u8> {
    data.as_chunks::<4>()
        .0
        .iter()
        .flat_map(|x| bf16::from_f32(f32::from_le_bytes(*x)).to_le_bytes())
        .collect()
}

// Layout for the SHA-256 pinned, uncompressed PyTorch ZIPs. Read only the
// contiguous FP32 storage for each named tensor, never deserialize pickle.
// Columns: output name, byte offset, optional weight-normalization gain offset.
fn layout() -> impl Iterator<Item = (&'static str, usize, Option<usize>)> {
    include_str!("layout.txt").lines().map(|line| {
        let mut fields = line.split_whitespace();
        (
            fields.next().unwrap(),
            fields.next().unwrap().parse().unwrap(),
            fields.next().map(|v| v.parse().unwrap()),
        )
    })
}
fn storage(raw: &[u8], offset: usize, elements: usize) -> Result<&[u8]> {
    raw.get(offset..)
        .and_then(|s| s.get(..elements * 4))
        .context("checkpoint storage out of bounds")
}
fn extract(g: &Gpu, inputs: &assets::Inputs, output: &mut Pack, specs: &[Spec]) -> Result<()> {
    for (key, start, gain) in layout() {
        let (_, shape, dtype) = specs
            .iter()
            .find(|s| s.0 == key)
            .context("unknown layout key")?;
        let source = match key.split_once('.').unwrap().0 {
            "carrier" => "44_1_khz/73999_iteration/enc_c.ckpt",
            "embed" => "44_1_khz/73999_iteration/dec_c.ckpt",
            "enc" | "dec" => "weights.pth",
            _ => anyhow::bail!("unexpected tensor {key}"),
        };
        let raw = &inputs[source];
        let n = shape.iter().product();
        let data = storage(raw, start, n)?;
        let bytes = if let Some(offset) = gain {
            let rows = shape[0];
            let scale = g.upload(storage(raw, offset, rows)?)?;
            let v = g.upload(data)?;
            let w = g.bf(n)?;
            g.run(
                "codec_norm",
                [rows, 1, 1],
                256,
                0,
                &[v.p, scale.p, w.p, (n / rows) as u64],
            );
            g.read(&w)
        } else if *dtype == Dtype::BF16 {
            cast_bf16(data)
        } else {
            data.to_vec()
        };
        ensure!(
            output.insert(key.to_owned(), bytes).is_none(),
            "duplicate key {key}"
        );
    }
    Ok(())
}

fn filters(g: &Gpu, out: &mut Pack) -> Result<()> {
    for (src, dst) in [(147, 160), (160, 147)] {
        let n = (src + 14) * dst;
        let table = g.bytes(n * 4)?;
        g.map("sinc_table", n, &[table.p, src as u64, dst as u64]);
        out.insert(format!("sinc{}", src * 300), g.read(&table));
    }
    // Fixed, periodic, untrained Hann coefficients. The last bit across
    // vector math libraries varies even for an identical FP32 phase.
    out.insert("window".to_owned(), hann());
    Ok(())
}

fn hann() -> Vec<u8> {
    include_str!("hann4096.txt")
        .split_ascii_whitespace()
        .flat_map(|s| {
            s.parse::<f32>()
                .expect("bad Hann coefficient")
                .to_le_bytes()
        })
        .collect()
}

fn convert(inputs: &assets::Inputs, dst: &Path) -> Result<()> {
    let model = SafeTensors::deserialize(&inputs["model.safetensors"])?;
    let specs = schema()?;
    let mut out = Pack::new();
    let mut g = Gpu::context(Mode::Common)?;
    let lt_calls = schedule::generate(&mut g, &model, &mut out)?;
    let metadata = provenance::create(&g.hardware, bias::Bias::version(), lt_calls);
    extract(&g, inputs, &mut out, &specs)?;
    filters(&g, &mut out)?;
    drop(g);
    for (name, shape, dtype) in &specs {
        if out.contains_key(*name) {
            continue;
        }
        let t = model.tensor(name)?;
        ensure!(t.shape() == shape, "wrong dimensions for {name}");
        let bytes = match (t.dtype(), *dtype) {
            (Dtype::F32, Dtype::BF16) => cast_bf16(t.data()),
            (Dtype::I8, Dtype::I8) => t.data().to_vec(),
            _ => anyhow::bail!("unexpected type for {name}"),
        };
        out.insert(name.to_string(), bytes);
    }
    ensure!(out.len() == specs.len(), "unexpected pack tensor count");
    let tensors = specs
        .into_iter()
        .map(|(name, shape, dtype)| {
            let view =
                TensorView::new(dtype, shape, &out[name]).with_context(|| name.to_owned())?;
            Ok((name, view))
        })
        .collect::<Result<Vec<_>>>()?;
    let tmp = assets::Pending::new(dst)?;
    serialize_to_file(tensors, Some(metadata), &tmp.0)?;
    fs::File::open(&tmp.0)?.sync_all()?;
    tmp.publish(dst)
}

fn lock_directory(dir: &Path) -> Result<fs::File> {
    fs::create_dir_all(dir)?;
    let lock = fs::File::open(dir)?;
    lock.lock().context("cannot lock model directory")?;
    Ok(lock)
}
/// Acquire only the six public source files, without initializing CUDA.
pub fn download(dir: &Path) -> Result<()> {
    assets::preflight(dir, false)?;
    let _lock = lock_directory(dir)?;
    assets::open(dir, false, false)?;
    Ok(())
}

/// Reuse a prepared pair, or build it from locally verified, pinned files.
/// With offline=true, missing files are errors. Existing files are never replaced.
pub fn prepare(dir: &Path, offline: bool) -> Result<(PathBuf, PathBuf)> {
    let pack = dir.join("pack.safetensors");
    let tokenizer = dir.join(assets::TOKENIZER);
    if !pack.try_exists()? {
        assets::preflight(dir, offline)?;
        let _lock = lock_directory(dir)?;
        if !pack.try_exists()? {
            let inputs = assets::open(dir, offline, false)?;
            convert(&inputs, &pack)?;
            return Ok((pack, tokenizer));
        }
    }
    ensure!(pack.is_file(), "pack is not a regular file");
    let file = fs::File::open(&pack)?;
    // The caller keeps model files immutable while using the engine.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    checked_tensors(&map).context("invalid cached pack, use a fresh model directory")?;
    assets::open(dir, offline, true)?;
    Ok((pack, tokenizer))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn periodic_hann() {
        use sha2::{Digest, Sha256};
        let data = hann();
        assert_eq!(data.len(), 4096 * 4);
        assert_eq!(
            format!("{:x}", Sha256::digest(&data)),
            "7e3eb75b5a835708725bac83d6e38d20570978e23d922d9d99a602850d8106f8"
        );
        for (i, chunk) in data.as_chunks::<4>().0.iter().enumerate() {
            let mathematical = (std::f64::consts::PI * i as f64 / 4096.).sin().powi(2);
            assert!((f32::from_le_bytes(*chunk) as f64 - mathematical).abs() < 4e-7);
        }
    }
    #[test]
    fn storage_map_covers_codec_and_watermark() {
        let specs = schema().unwrap();
        assert_eq!(specs.len(), 716);
        let table: HashMap<_, _> = layout().map(|(k, o, g)| (k, (o, g))).collect();
        assert_eq!(table.len(), 240);
        for (k, s, t) in specs {
            let module = k.split('.').next().unwrap();
            if matches!(module, "enc" | "dec" | "carrier" | "embed") {
                let (offset, gain) = table[k];
                assert!(offset.is_multiple_of(4));
                assert_eq!(gain.is_some(), t == Dtype::BF16 && s.len() == 3);
            }
        }
        assert!(storage(&[0; 4], 1, 1).is_err());
    }
}
