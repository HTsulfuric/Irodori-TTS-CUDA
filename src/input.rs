use crate::{
    codec,
    gpu::{Buf, Gpu},
    rf::Kv,
};
use anyhow::{Context, Result, ensure};
use std::path::Path;
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;
const BERT: &str = "pretrained_text_backbone.backbone";
const S: usize = 768;
const D: usize = 1280;
// Two K-weighting stages for the 48 kHz mono reference.
fn normalize(audio: &mut [f32]) -> Result<()> {
    let mut y = audio.to_vec();
    for (a, b) in [
        (
            [-1.6906996f32, 0.7325047],
            [1.5351828, -2.691804, 1.1984262],
        ),
        ([-1.9900763, 0.9901009], [0.9950443, -1.9900886, 0.9950443]),
    ] {
        let (mut x1, mut x2, mut y1, mut y2) = (0., 0., 0., 0.);
        for x in &mut y {
            let v = (b[0] * *x + b[1] * x1 + b[2] * x2) - a[0] * y1 - a[1] * y2;
            x2 = x1;
            x1 = *x;
            y2 = y1;
            y1 = v;
            *x = v;
        }
    }
    let window = 19200usize;
    let step = 4800;
    let frames = 1 + y.len().saturating_sub(window).div_ceil(step);
    y.resize((frames - 1) * step + window, 0.);
    let blocks: Vec<f32> = y
        .windows(window)
        .step_by(step)
        .map(|w| (w.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / window as f64) as f32)
        .collect();
    let above = |threshold: f32| -> Result<f32> {
        let mut s = 0.;
        let mut n = 0;
        for &e in &blocks {
            if -0.691 + 10. * e.log10() > threshold {
                s += e;
                n += 1;
            }
        }
        ensure!(n > 0, "silent reference");
        Ok(-0.691 + 10. * (s / n as f32).log10())
    };
    let loud = above((above(-70.)? - 10.).max(-70.))?;
    let peak = audio.iter().map(|x| x.abs()).fold(0f32, f32::max);
    let gain = 10f32.powf((-16. - loud) / 20.).min(1. / peak);
    ensure!(gain.is_finite() && gain > 0.);
    for x in audio {
        *x *= gain;
    }
    Ok(())
}
pub fn reference(g: &Gpu, path: &Path) -> Result<Vec<f32>> {
    let reader = hound::WavReader::open(path)?;
    let fmt = reader.spec();
    ensure!(
        fmt.sample_rate == 48000
            && fmt.channels == 1
            && fmt.sample_format == hound::SampleFormat::Int
            && matches!(fmt.bits_per_sample, 16 | 24),
        "expected 48 kHz mono PCM16 or PCM24 WAV"
    );
    ensure!(
        (19200..=480000).contains(&reader.duration()),
        "reference must be 0.4–10 s"
    );
    let scale = (1u32 << (fmt.bits_per_sample - 1)) as f32;
    let samples = reader.duration() as usize;
    let mut audio = reader
        .into_samples::<i32>()
        .map(|x| x.map(|v| v as f32 / scale))
        .collect::<Result<Vec<_>, _>>()?;
    ensure!(audio.len() == samples, "truncated WAV");
    normalize(&mut audio)?;
    codec::encode(g, &audio)
}
pub fn tokenizer(path: &Path) -> Result<Tokenizer> {
    let tok = Tokenizer::from_file(path).map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(
        tok.token_to_id("<s>") == Some(1) && tok.get_vocab_size(true) == 102414,
        "wrong tokenizer"
    );
    Ok(tok)
}
fn normalized(text: &str) -> String {
    let mut s = String::new();
    for c in text.replace(r"\[n\]", "").replace("[n]", "").chars() {
        let v = match c {
            '▼'
            | '♀'
            | '♂'
            | '《'
            | '》'
            | '≪'
            | '≫'
            | '\u{e63e}'
            | '①'..='⑥'
            | '⎯'
            | '⏤'
            | '─'
            | '━' => continue,
            '…' if s.ends_with("……") => continue,
            '\t' | '　' => ' ',
            '♥' => '♡',
            '●' | '◯' | '〇' => '○',
            '˗' | '‐'..='‒' | '⁃' | '−' => '-',
            '―' | '⸺' | '⸻' => '—',
            '～' | '〜' => 'ー',
            v => v,
        };
        s.push(v);
    }
    while let Some(first) = s.chars().next() {
        let end = match first {
            '「' => '」',
            '『' => '』',
            '（' => '）',
            '【' => '】',
            '(' => ')',
            _ => break,
        };
        if !s.ends_with(end) {
            break;
        }
        let mut depth = 0;
        let mut all = true;
        for (i, c) in s.char_indices() {
            if c == first {
                depth += 1;
            } else if c == end {
                depth -= 1;
            }
            if depth == 0 && i + c.len_utf8() < s.len() {
                all = false;
                break;
            }
        }
        if !all || depth != 0 {
            break;
        }
        s = s[first.len_utf8()..s.len() - end.len_utf8()].to_string();
    }
    s.nfkc()
        .collect::<String>()
        .replace("...", "…")
        .replace("..", "…")
        .trim()
        .to_string()
}
pub fn ids(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    ensure!(text.len() <= 4096, "input too long");
    let text = normalized(text);
    ensure!(
        !text.is_empty() && !text.contains(['<', '>', '[', ']']),
        "expected a nonempty plain sentence"
    );
    let enc = tok
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut ids = vec![1];
    ids.extend(enc.get_ids());
    ensure!(
        (2..=128).contains(&ids.len()) && ids.iter().all(|id| *id < 102414),
        "unsupported text length or ID"
    );
    Ok(ids)
}
fn rope(g: &Gpu, x: &Buf, n: usize, pitch: usize, split: bool, theta: f32) -> Result<Buf> {
    let z = g.bf(n * S)?;
    assert!(x.n() >= (n - 1) * pitch + S);
    g.map(
        "rope",
        n * S,
        &[x.p, z.p, pitch as _, split as _, theta.to_bits() as _],
    );
    Ok(z)
}
fn mlp(g: &Gpu, x: &Buf, k: &str, n: usize) -> Result<Buf> {
    let u = g.linear(x, &format!("{k}.w1"), n)?;
    let v = g.linear(x, &format!("{k}.w3"), n)?;
    g.linear(&g.point(&u, &v, 6)?, &format!("{k}.w2"), n)
}
pub fn text(g: &Gpu, ids: &[u32]) -> Result<Buf> {
    let n = ids.len();
    let x = g.bf(n * S)?;
    let table = g.w(&format!("{BERT}.embeddings.tok_embeddings.weight"));
    for (i, &id) in ids.iter().enumerate() {
        g.copy(&x.at(i * S, S), &table.at(id as usize * S, S));
    }
    let mut x = g.norm(&x, &format!("{BERT}.embeddings.norm"), S, true)?;
    for i in 0..25 {
        let k = format!("{BERT}.layers.{i}");
        let local = i % 3 != 0;
        let h = if i == 0 {
            x.clone()
        } else {
            g.norm(&x, &format!("{k}.attn_norm"), S, true)?
        };
        let p = g.linear(&h, &format!("{k}.attn.Wqkv"), n)?;
        let theta = if local { 10000. } else { 160000. };
        let q = rope(g, &p, n, 3 * S, true, theta)?;
        let key = rope(g, &p.at(S, p.n() - S), n, 3 * S, true, theta)?;
        let v = p.at(2 * S, p.n() - 2 * S);
        let a = g.attn(&q, &key, &v, None, n, n, S, 3 * S, local)?;
        x = g.point(&x, &g.linear(&a, &format!("{k}.attn.Wo"), n)?, 0)?;
        let h = g.norm(&x, &format!("{k}.mlp_norm"), S, true)?;
        let p = g.linear(&h, &format!("{k}.mlp.Wi"), n)?;
        let gelu = g.bf(n * 3072)?;
        g.map("geglu", gelu.n(), &[p.p, gelu.p]);
        x = g.point(&x, &g.linear(&gelu, &format!("{k}.mlp.Wo"), n)?, 0)?;
    }
    let x = g.norm(&x, &format!("{BERT}.final_norm"), S, true)?;
    let proj = g.linear(&x, "text_encoder.projector", n)?;
    let h = g.norm(&x, "text_encoder.residual_norm", S, false)?;
    let h = g.linear(&h, "text_encoder.residual_up", n)?;
    let residual = g.linear(&g.point(&h, &h, 2)?, "text_encoder.residual_down", n)?;
    g.norm(&g.point(&proj, &residual, 0)?, "text_norm", 512, false)
}
pub fn speaker(g: &Gpu, z: &[f32]) -> Result<Buf> {
    let n = z.len().div_ceil(128);
    let mut data = z.to_vec();
    data.resize(n * 128, 0.);
    let x = g.linear(&g.bf_in(&data)?, "speaker_encoder.in_proj", n)?;
    let mut x = g.point(&x, &x, 4)?;
    for i in 0..8 {
        let k = format!("speaker_encoder.blocks.{i}");
        let h = g.norm(&x, &format!("{k}.attention_norm"), S, false)?;
        let proj = |s: &str| g.linear(&h, &format!("{k}.attention.{s}"), n);
        let rot = |s: &str| {
            rope(
                g,
                &g.norm(
                    &proj(&format!("w{s}"))?,
                    &format!("{k}.attention.{s}_norm"),
                    64,
                    false,
                )?,
                n,
                S,
                false,
                10000.,
            )
        };
        let q = rot("q")?;
        let key = rot("k")?;
        let v = proj("wv")?;
        let y = g.attn(&q, &key, &v, None, n, n, S, S, false)?;
        let a = g.point(&proj("gate")?, &y, 7)?;
        x = g.point(&x, &g.linear(&a, &format!("{k}.attention.wo"), n)?, 0)?;
        let h = g.norm(&x, &format!("{k}.mlp_norm"), S, false)?;
        x = g.point(&x, &mlp(g, &h, &format!("{k}.mlp"), n)?, 0)?;
    }
    let x = g.norm(&x, "speaker_norm", S, false)?;
    let out = g.bf((n + 1) * S)?;
    g.copy(&out.at(S, n * S), &x);
    g.map("mean", S, &[x.p, out.p, n as _]);
    Ok(out)
}
pub fn project(g: &Gpu, x: &Buf, speaker: bool) -> Result<Vec<(Buf, Buf)>> {
    let rows = x.n() / if speaker { S } else { 512 };
    let suffix = if speaker { "speaker" } else { "text" };
    (0..12)
        .map(|i| {
            let a = format!("blocks.{i}.attention");
            let k = g.linear(x, &format!("{a}.wk_{suffix}"), rows)?;
            let v = g.linear(x, &format!("{a}.wv_{suffix}"), rows)?;
            Ok((g.norm(&k, &format!("{a}.k_norm"), 64, false)?, v))
        })
        .collect()
}
pub fn context(g: &Gpu, text: &Buf, sp: &[(Buf, Buf)]) -> Result<Kv> {
    let n = text.n() / 512;
    let m = sp[0].0.n() / D;
    let cat = |a: &Buf, b: &Buf| -> Result<Buf> {
        let buf = g.bf((n + m) * D)?;
        g.copy(&buf.at(0, n * D), a);
        g.copy(&buf.at(n * D, m * D), b);
        Ok(buf)
    };
    let layers = project(g, text, false)?
        .into_iter()
        .zip(sp)
        .map(|((k, v), (sk, sv))| Ok((cat(&k, sk)?, cat(&v, sv)?)))
        .collect::<Result<_>>()?;
    Ok(Kv {
        text: n,
        speaker: m,
        layers,
    })
}
pub fn duration(g: &Gpu, txt: &Buf, sp: &Buf) -> Result<usize> {
    let n = txt.n() / 512;
    let root = "duration_predictor";
    let mut x = g.linear(txt, "duration_predictor.token_input_proj", n)?;
    let summary = sp.at(0, S);
    let vec = g.point(&summary, &summary, 2)?;
    for i in 0..3 {
        let b = format!("{root}.token_blocks.{i}");
        let m = g.linear(&vec, &format!("{b}.modulation"), 1)?;
        let factor = m.at(1024, 1024);
        let factor = g.point(&factor, &factor, 5)?;
        let gate = m.at(2048, 1024);
        let gate = g.point(&gate, &gate, 3)?;
        let h = g.norm(&x, &format!("{b}.norm"), 1024, false)?;
        let h = g.point(&g.point(&h, &factor, 1)?, &m.at(0, 1024), 0)?;
        let update = mlp(g, &h, &format!("{b}.mlp"), n)?;
        x = g.point(&x, &g.point(&update, &gate, 1)?, 0)?;
    }
    let logits = g.linear(
        &g.norm(&x, "duration_predictor.token_out_norm", 1024, false)?,
        "duration_predictor.token_out_proj",
        n,
    )?;
    let total = g
        .bf_out(&logits)
        .into_iter()
        .map(|v| if v > 20. { v } else { v.exp().ln_1p() })
        .sum::<f32>();
    ensure!(total.is_finite(), "invalid duration");
    let value = total
        .ln_1p()
        .exp_m1()
        .round_ties_even()
        .max(crate::MIN_FRAMES as f32) as usize;
    Some(value)
        .filter(|n| *n <= crate::MAX_FRAMES)
        .context("maximum supported length is 500 audio frames")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalize_plain_sentence() {
        assert_eq!(
            normalized("「（今日は早かったね！）」"),
            "今日は早かったね!"
        );
        assert_eq!(normalized("「あ」「い」"), "「あ」「い」");
        assert_eq!(normalized("ＡＢ〜Ｃ………。"), "ABーC……。");
    }
    #[test]
    fn reject_silent_reference() {
        assert!(normalize(&mut [0.; 19200]).is_err());
    }
}
