//! RF40 time-only conditioning. Project each time at its actual inference
//! batch size so cuBLAS sees the same small matrices as the reference runtime.
use super::{Pack, bias::Bias, cast_bf16};
use crate::gpu::{Buf, Gpu};
use anyhow::{Result, ensure};
use safetensors::{Dtype, SafeTensors};

fn time(i: usize) -> f32 {
    let u = if i < 20 {
        i as f32 * 0.025
    } else {
        (-0.025f32).mul_add((40 - i) as f32, 1.)
    };
    (1. - u) * 0.999
}
fn input(g: &Gpu, t: f32, batch: usize) -> Result<Buf> {
    let mut x = g.bf(batch * 512)?;
    g.map("time_input", x.n(), &[x.p, t.to_bits() as u64]);
    for layer in ["cond_module.0", "cond_module.2", "cond_module.4"] {
        x = g.linear(&x, layer, batch)?;
        if layer != "cond_module.4" {
            x = g.point(&x, &x, 2)?;
        }
    }
    Ok(x)
}

fn modulation(
    lt: Option<&Bias>,
    g: &Gpu,
    x: &Buf,
    part: usize,
    layer: &str,
    batch: usize,
    lt_calls: &mut usize,
) -> Result<Buf> {
    let k = ["shift", "scale", "gate"][part];
    let y = g.point(x, x, 2)?;
    let y = g.linear(&y, &format!("{layer}.{k}_down"), batch)?;
    let up = format!("{layer}.{k}_up");
    let y = if let Some(out) = lt.and_then(|op| op.run(g, &y, &up)) {
        *lt_calls += 1;
        out
    } else {
        g.addmm(&y, &up, batch)?
    };
    let y = g.point(&y, x, 0)?;
    match part {
        1 => g.point(&y, &y, 5),
        2 => g.point(&y, &y, 3),
        _ => Ok(y),
    }
}

pub(super) fn generate(g: &mut Gpu, model: &SafeTensors<'_>, out: &mut Pack) -> Result<usize> {
    let mut lt_calls = 0;
    for key in model
        .names()
        .into_iter()
        .filter(|s| s.starts_with("cond_module.") || s.contains("_adaln."))
    {
        let t = model.tensor(key)?;
        ensure!(t.dtype() == Dtype::F32, "expected float time parameters");
        g.add_weight(key.to_owned(), g.upload(&cast_bf16(t.data()))?);
    }
    for (start, batch) in [(0, 3), (20, 1)] {
        let lt = if batch == 3 { Bias::new(g) } else { None };
        let mut steps = vec![];
        let table = g.bf(20 * 12 * 2 * 3 * batch * 1280)?;
        let mut cursor = 0;
        for i in start..start + 20 {
            steps.extend_from_slice(&(time(i + 1) - time(i)).to_le_bytes());
            let x = input(g, time(i), batch)?;
            let part = |k| -> Result<Buf> {
                let y = g.bf(batch * 1280)?;
                for row in 0..batch {
                    g.copy(&y.at(row * 1280, 1280), &x.at((3 * row + k) * 1280, 1280));
                }
                Ok(y)
            };
            let parts = [part(0)?, part(1)?, part(2)?];
            for block in 0..12 {
                for sub in ["attention", "mlp"] {
                    let layer = format!("blocks.{block}.{sub}_adaln");
                    for (k, part) in parts.iter().enumerate() {
                        let y = modulation(lt.as_ref(), g, part, k, &layer, batch, &mut lt_calls)?;
                        g.copy(&table.at(cursor, y.n()), &y);
                        cursor += y.n();
                    }
                }
            }
        }
        ensure!(cursor == table.n(), "invalid RF40 table length");
        out.insert(format!("steps{batch}"), steps);
        out.insert(format!("mods{batch}"), g.read(&table));
    }
    Ok(lt_calls)
}

#[test]
fn rf40_grid() {
    assert_eq!(time(0), 0.999);
    assert_eq!(time(40), 0.);
    for i in 0..40 {
        assert!(time(i) > time(i + 1));
        assert_eq!(time(i) >= 0.5, i < 20);
    }
}
