//! Fixed Irodori payload. The waveform is returned only after all checks pass.
use crate::gpu::{Buf, Gpu};
use anyhow::{Result, ensure};
use rustfft::{Fft, FftPlanner, num_complex::Complex32 as C};
use std::sync::{Arc, LazyLock};
const FFT: usize = 4096;
const HOP: usize = 2048;
const BINS: usize = 2049;
const BAND: usize = 1024;
const ENERGY: f32 = 0.0028372008;
const PAYLOAD: &[u8; 5] = b"IRDTS";

fn payload_bits() -> u64 {
    PAYLOAD.iter().fold(0u64, |x, &v| (x << 8) | u64::from(v))
}

struct Plans {
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
}
// Plans are immutable and contain no input data. Scratch is per utterance.
static PLANS: LazyLock<Plans> = LazyLock::new(|| {
    let mut planner = FftPlanner::new();
    Plans {
        forward: planner.plan_fft_forward(FFT),
        inverse: planner.plan_fft_inverse(FFT),
    }
});

fn resample(g: &Gpu, x: &[f32], down: bool) -> Result<Vec<f32>> {
    let (input, output, coeff) = if down {
        (160, 147, "sinc48000")
    } else {
        (147, 160, "sinc44100")
    };
    let mut padded = vec![0.; x.len() + input + 14];
    padded[7..7 + x.len()].copy_from_slice(x);
    let z = g.conv(
        &g.floats(&padded)?,
        g.w(coeff),
        1,
        output,
        1,
        input + 14,
        input,
        1,
        false,
    )?;
    let data = g.f_out(&z);
    let pitch = data.len() / output;
    Ok((0..(x.len() * output).div_ceil(input))
        .map(|i| data[(i % output) * pitch + i / output])
        .collect())
}
fn power(x: &[f32]) -> f32 {
    (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len() as f64) as f32
}
fn layer(g: &Gpu, x: &Buf, key: &str, ic: usize, oc: usize, k: usize, width: usize) -> Result<Buf> {
    let w = |name: &str| g.w(&format!("{key}.{name}"));
    let conv = |name: &str| g.conv(x, w(name), ic, oc, BINS, k, 1, 1, false);
    let a = conv("conv.weight")?;
    let b = conv("gate.weight")?;
    let n = BINS * width;
    // Both pointwise kernels can update the first convolution in place.
    let out = a;
    let stats = g.bytes(oc * 8)?;
    let grid = [n.div_ceil(256), oc, 1];
    g.run(
        "scvalue",
        grid,
        256,
        0,
        &[out.p, b.p, w("conv.bias").p, w("gate.bias").p, n as _],
    );
    g.run("scstats", [oc, 1, 1], 256, 0, &[out.p, stats.p, n as _]);
    g.run(
        "scapply",
        grid,
        256,
        0,
        &[out.p, stats.p, w("bn.weight").p, w("bn.bias").p, n as _],
    );
    Ok(out)
}
// cuDNN uses a different numerical path for widths 3, 5, 7 and 9 on the
// validated RTX 3070 profile. STFT widths are always odd.
fn supports_gate96(width: usize) -> bool {
    (11..=433).contains(&width) && width % 2 == 1
}

fn fused_layers(g: &Gpu, features: Buf, input: Buf, width: usize) -> Result<Buf> {
    let pitch = (width + 1).next_multiple_of(4);
    let plane = (BINS + 2) * pitch + 128;
    let n = BINS * width;
    let padded = g.bytes(96 * plane * 4)?;
    g.run(
        "sc96_merge",
        [plane.div_ceil(256), 96, 1],
        256,
        0,
        &[
            features.p,
            input.p,
            g.w("carrier.linear.weight").p,
            g.w("carrier.linear.bias").p,
            padded.p,
            width as _,
            payload_bits(),
            pitch as _,
            plane as _,
        ],
    );
    drop(features);
    drop(input);
    // Both buffers are reused on the session stream. Only real positions
    // participate in scstats, with the same reduction order as the fallback.
    let out = g.bytes(96 * n * 4)?;
    let stats = g.bytes(96 * 8)?;
    let grid = [n.div_ceil(256), 96, 1];
    for i in 0..3 {
        let w = |name: &str| g.w(&format!("embed.main.{i}.{name}")).p;
        g.run(
            "sc96_gate",
            [(BINS * pitch).div_ceil(128), 3, 1],
            128,
            0,
            &[
                padded.p,
                w("paired"),
                w("conv.bias"),
                w("gate.bias"),
                out.p,
                width as _,
                pitch as _,
                plane as _,
            ],
        );
        g.run("scstats", [96, 1, 1], 256, 0, &[out.p, stats.p, n as _]);
        let bn = [out.p, stats.p, w("bn.weight"), w("bn.bias")];
        if i == 2 {
            // The final 1x1 layer still consumes compact NCHW.
            g.run(
                "scapply",
                grid,
                256,
                0,
                &[bn[0], bn[1], bn[2], bn[3], n as _],
            );
        } else {
            g.run(
                "sc96_apply",
                grid,
                256,
                0,
                &[
                    bn[0], bn[1], bn[2], bn[3], padded.p, width as _, pitch as _, plane as _,
                ],
            );
        }
    }
    Ok(out)
}

fn predict(g: &Gpu, carrier: &[f32], width: usize, fused: bool) -> Result<Buf> {
    let input = g.floats(carrier)?;
    let mut x = input.clone();
    for i in 0..3 {
        x = layer(
            g,
            &x,
            &format!("carrier.main.{i}"),
            if i == 0 { 1 } else { 32 },
            32,
            3,
            width,
        )?;
    }
    if fused {
        let x = fused_layers(g, x, input, width)?;
        return layer(g, &x, "embed.main.3", 96, 1, 1, width);
    }
    // One 2-bit symbol per time slot, MSB first, with a terminator at slot 20.
    let payload = payload_bits();
    let merged = g.bytes(96 * input.bytes)?;
    g.run(
        "scmerge",
        [carrier.len().div_ceil(256), 96, 1],
        256,
        0,
        &[
            x.p,
            input.p,
            g.w("carrier.linear.weight").p,
            g.w("carrier.linear.bias").p,
            merged.p,
            width as _,
            payload,
        ],
    );
    drop(input);
    x = merged;
    for i in 0..4 {
        x = layer(
            g,
            &x,
            &format!("embed.main.{i}"),
            96,
            if i == 3 { 1 } else { 96 },
            if i == 3 { 1 } else { 3 },
            width,
        )?;
    }
    Ok(x)
}
pub fn embed(g: &Gpu, pcm: &[f32]) -> Result<(Vec<f32>, &'static str)> {
    ensure!(
        pcm.len() >= 1920 && pcm.len() <= 1920 * crate::MAX_FRAMES,
        "unsupported watermark length"
    );
    let x = resample(g, pcm, true)?;
    let p = power(&x);
    ensure!(
        p.is_finite() && p > 0.,
        "cannot mark silence or nonfinite audio"
    );
    let scale = (ENERGY / p).sqrt();
    let padded = (x.len() / FFT + 1) * FFT;
    let width = padded / HOP + 1;
    let mut xnorm = vec![0.; padded];
    for (a, b) in xnorm.iter_mut().zip(&x) {
        *a = *b * scale;
    }
    let win = g.f_out(g.w("window"));
    let Plans {
        forward: fft,
        inverse: ifft,
    } = &*PLANS;
    let mut scratch = vec![
        C::default();
        fft.get_inplace_scratch_len()
            .max(ifft.get_inplace_scratch_len())
    ];
    let mut spectrum = vec![C::default(); FFT];
    let mut carrier = vec![0f32; BINS * width];
    let mut phases = vec![C::default(); carrier.len()];
    for t in 0..width {
        for j in 0..FFT {
            let u = t * HOP + j;
            let pos = if u < HOP {
                HOP - u
            } else if u >= padded + HOP {
                2 * padded + HOP - 2 - u
            } else {
                u - HOP
            };
            spectrum[j] = C::new(xnorm[pos] * win[j], 0.);
        }
        fft.process_with_scratch(&mut spectrum, &mut scratch);
        for f in 0..BINS {
            carrier[f * width + t] = spectrum[f].norm();
            phases[f * width + t] = spectrum[f];
        }
    }
    let fused = g.dispatch.enabled() && supports_gate96(width);
    let prediction = predict(g, &carrier, width, fused)?;
    // Phase is independent of the predicted watermark. Use the original
    // atan2 and sin/cos on CPU while cuDNN works on the same spectrum.
    for z in &mut phases {
        *z = C::from_polar(1., z.arg());
    }
    let target = power(&carrier).sqrt() / 10f32.powf(47. / 20.);
    let mark = g.f_out(&prediction);
    drop(prediction);
    ensure!(
        mark.len() == carrier.len() && mark.iter().all(|a| a.is_finite()),
        "invalid SilentCipher prediction"
    );
    let mut ola = vec![0.; padded + FFT];
    let mut norm = ola.clone();
    let mut changed = 0;
    for t in 0..width {
        let energy = (0..BAND).map(|f| mark[f * width + t].powi(2)).sum::<f32>() / BINS as f32;
        ensure!(energy.is_finite() && energy > 0., "empty watermark");
        for f in 0..BINS {
            let i = f * width + t;
            let mag = carrier[i];
            let out = if f < BAND {
                (mag - mark[i].abs() / energy.sqrt() * target).max(0.)
            } else {
                mag
            };
            if out != mag {
                changed += 1;
            }
            spectrum[f] = C::new(out * phases[i].re, out * phases[i].im);
            if f > 0 && f < HOP {
                spectrum[FFT - f] = spectrum[f].conj();
            }
        }
        ifft.process_with_scratch(&mut spectrum, &mut scratch);
        for j in 0..FFT {
            let pos = t * HOP + j;
            ola[pos] += spectrum[j].re * win[j] / FFT as f32;
            norm[pos] += win[j].powi(2);
        }
    }
    ensure!(changed > 0, "no payload embedded");
    let y: Vec<f32> = (HOP..HOP + x.len())
        .map(|i| ola[i] / norm[i] / scale)
        .collect();
    let mut out = resample(g, &y, false)?;
    out.truncate(pcm.len());
    ensure!(
        out.len() == pcm.len() && out.iter().all(|x| x.is_finite()) && out != pcm,
        "watermark failed"
    );
    Ok((out, if fused { "sc96_gate" } else { "cudnn" }))
}
pub fn pcm16(audio: &[f32]) -> Vec<u8> {
    audio
        .iter()
        .flat_map(|v| ((v * 32768.).round_ties_even().clamp(-32768., 32767.) as i16).to_le_bytes())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{C, PAYLOAD, payload_bits};

    #[test]
    fn only_verified_stft_grids_use_fused_gate() {
        for width in [1, 3, 5, 7, 9, 10, 12, 432, 434, 435] {
            assert!(!super::supports_gate96(width));
        }
        for width in (11usize..=433).step_by(2) {
            assert!(super::supports_gate96(width));
            let pitch = (width + 1).next_multiple_of(4);
            let plane = (super::BINS + 2) * pitch + 128;
            let last_vector_end = (super::BINS * pitch).next_multiple_of(128) + 2 * pitch + 4;
            assert!(plane >= last_vector_end && plane.is_multiple_of(4));
        }
    }

    #[test]
    fn message_symbols_are_msb_first() {
        for j in 0..20 {
            let sym = (payload_bits() >> (38 - 2 * j)) & 3;
            assert_eq!(sym, u64::from((PAYLOAD[j / 4] >> (6 - 2 * (j % 4))) & 3));
        }
    }
    #[test]
    fn precomputing_phase_keeps_signed_zero_and_rounding() {
        for re in [-0.0, 0., -0.75, 0.007, 13.5] {
            for im in [-0., 0., -1., 0.31] {
                let z = C::new(re, im);
                let unit = C::from_polar(1., z.arg());
                for mag in [0., 0.004, 2.51, z.norm()] {
                    let expected = C::from_polar(mag, z.arg());
                    assert_eq!((mag * unit.re).to_bits(), expected.re.to_bits());
                    assert_eq!((mag * unit.im).to_bits(), expected.im.to_bits());
                }
            }
        }
    }
    #[test]
    fn pcm_rounding_saturates() {
        let pcm = super::pcm16(&[-1.5, -1., 0., 0.5 / 32768., 1.5 / 32768., 1.]);
        let v: Vec<_> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect();
        assert_eq!(v, [-32768, -32768, 0, 0, 2, 32767]);
    }
}
