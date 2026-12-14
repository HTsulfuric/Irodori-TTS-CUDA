//! Irodori v5-Small RF40. Single GPU, one fixed speaker per session, one or more clips.
mod codec;
mod conv;
mod gpu;
mod input;
pub mod prepare;
mod reference;
mod rf;
mod tuned;
mod watermark;

use anyhow::{Result, ensure};
pub use gpu::OutOfMemory;
use gpu::{Buf, Gpu};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
pub use tuned::Mode;
const MIN_FRAMES: usize = 13; // ceil(0.5 s at 25 Hz)
const MAX_FRAMES: usize = 500;
const HOP: usize = 1920;

pub struct Session {
    // Drop the graphs before their parameter buffers, modules and stream.
    cache: rf::Cache,
    tokenizer: tokenizers::Tokenizer,
    speaker: Buf,
    reference_info: Value,
    pack_info: Value,
    fixed: Vec<(Buf, Buf)>,
    gpu: Gpu,
}
pub struct Speech {
    pub pcm: Vec<u8>,
    pub frames: usize,
    pub tokens: usize,
    pub elapsed_ms: f64,
    pub diagnostics: Value,
}

fn manual(seconds: f64) -> Result<usize> {
    ensure!(
        seconds.is_finite() && seconds > 0. && seconds <= MAX_FRAMES as f64 / 25.,
        "seconds must be positive and at most 20"
    );
    Ok((seconds.max(0.5) * 48000.) as usize)
}

// Detect trailing silence with a zero-padded 20-frame window. A trailing
// partial frame is cut in sample space, before SilentCipher.
fn kept_samples(z: &[f32], target: usize) -> usize {
    let n = z.len() / 32;
    let width = 20 * 32;
    for i in 0..n {
        let y = &z[32 * i..(32 * i + width).min(z.len())];
        let mean = y.iter().sum::<f32>() / width as f32;
        let var = y.iter().map(|x| x * x).sum::<f32>() / width as f32 - mean * mean;
        if mean.abs() < 0.1 && var < 0.05 * 0.05 {
            return if i == 0 { target } else { target.min(i * HOP) };
        }
    }
    target
}
impl Session {
    pub fn open(pack: &Path, tokenizer: &Path, reference: &Path) -> Result<Self> {
        Self::open_with(pack, tokenizer, reference, Mode::Auto)
    }
    pub fn open_with(
        pack: &Path,
        tokenizer: &Path,
        reference: &Path,
        mode: Mode<'_>,
    ) -> Result<Self> {
        Self::from_sources(pack, tokenizer, reference::Sources::parse(reference)?, mode)
    }
    /// One speaker, independent clips in temporal order.
    pub fn open_wavs(
        pack: &Path,
        tokenizer: &Path,
        wavs: &[impl AsRef<Path>],
        mode: Mode<'_>,
    ) -> Result<Self> {
        let paths = wavs.iter().map(|p| p.as_ref().to_owned()).collect();
        Self::from_sources(pack, tokenizer, reference::Sources::Wavs(paths), mode)
    }
    fn from_sources(
        pack: &Path,
        tokenizer: &Path,
        sources: reference::Sources,
        mode: Mode<'_>,
    ) -> Result<Self> {
        let tokenizer = input::tokenizer(tokenizer)?;
        let (gpu, pack_info) = Gpu::open(pack, mode)?;
        let z = sources.encode(&gpu)?;
        let speaker = input::speaker(&gpu, &z.values)?;
        let reference_info = z.info();
        ensure!(
            reference_info["speaker_tokens"] == speaker.n() / 768,
            "unexpected speaker shape"
        );
        let fixed = input::project(&gpu, &speaker, true)?;
        gpu.sync();
        Ok(Self {
            gpu,
            tokenizer,
            speaker,
            reference_info,
            pack_info,
            fixed,
            cache: rf::Cache::default(),
        })
    }
    pub fn info(&self) -> Value {
        json!({"pack":self.pack_info,"pool_bytes":self.gpu.pool(),"conv_cache":self.gpu.conv_cache.borrow().info(),"reference":self.reference_info,"hardware":self.gpu.hardware.info(),"specialized":self.gpu.dispatch.enabled(),
            "reason":self.gpu.dispatch.reason,"sample_rate":48000,"channels":1,"backend":"rf40+decoder","pcm":"s16le"})
    }
    pub fn synthesize(&mut self, text: &str, seed: u64) -> Result<Speech> {
        self.speak(text, seed, None)
    }
    pub fn speak(&mut self, text: &str, seed: u64, seconds: Option<f64>) -> Result<Speech> {
        let result = self.render(text, seed, seconds);
        if result.as_ref().is_err_and(|e| e.is::<OutOfMemory>()) {
            // No partial PCM is returned. Keep the model and speaker, but free
            // shape-dependent storage so a shorter request can succeed.
            self.cache = rf::Cache::default();
            self.gpu.release_unused();
        }
        result
    }
    fn render(&mut self, text: &str, seed: u64, seconds: Option<f64>) -> Result<Speech> {
        let start = Instant::now();
        ensure!(
            seed <= i64::MAX as u64,
            "seed must fit a nonnegative signed 64-bit integer"
        );
        let fixed = seconds.map(manual).transpose()?;
        let ids = input::ids(&self.tokenizer, text)?;
        let g = &self.gpu;
        g.conv_cache.borrow_mut().begin_request();
        let encoded = input::text(g, &ids)?;
        let target = match fixed {
            Some(samples) => samples,
            None => input::duration(g, &encoded, &self.speaker)? * HOP,
        };
        let frames = target.div_ceil(HOP);
        let ctx = input::context(g, &encoded, &self.fixed)?;
        let (y, hit) = self.cache.sample(g, &ctx, frames, seed)?;
        let latent = g.bf_out(&y.output);
        let keep = kept_samples(&latent, target);
        let mut decoded = codec::decode_host(g, latent)?;
        decoded.truncate(keep);
        let (marked, watermark_path) = watermark::embed(g, &decoded)?;
        let pcm = watermark::pcm16(&marked);
        ensure!(
            pcm != watermark::pcm16(&decoded),
            "no signal change after watermarking"
        );
        ensure!(
            pcm.len() == keep * 2 && pcm.iter().any(|&v| v != 0),
            "empty or incomplete PCM"
        );
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
        let keys = frames + ctx.width();
        let diagnostics = json!({"conv_cache":g.conv_cache.borrow().info(),
             "watermark_path":watermark_path,
             "attention":g.rf_attention(frames,keys).unwrap_or("attend"),"keys":keys,"pool_bytes":g.pool(),"tokens":ids.len(),"frames":frames,"samples":keep,"target_samples":target,
             "pcm_ms":elapsed_ms,"seed":seed,"miss":!hit,"graph_hit":hit,"graph_pairs":self.cache.len(),
             "graph_buffer_bytes":self.cache.bytes(),"graph_workspace": self.cache.info(&y),"dispatch":g.dispatch.info(frames)});
        Ok(Speech {
            pcm,
            frames,
            tokens: ids.len(),
            elapsed_ms,
            diagnostics,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sample_lengths() {
        assert!(manual(f64::NAN).is_err() && manual(-1.).is_err() && manual(20.01).is_err());
        assert_eq!(manual(0.1).unwrap(), 24000);
        assert_eq!(manual(1.921).unwrap(), 92208);
        assert_eq!(manual(20.).unwrap(), 960000);
        let mut z = vec![1.; 32 * 50];
        z[32 * 30..].fill(0.);
        assert_eq!(kept_samples(&z, 50 * HOP), 30 * HOP);
        assert_eq!(kept_samples(&z, 12345), 12345);
    }
}
