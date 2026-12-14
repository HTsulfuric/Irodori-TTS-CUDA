use crate::gpu::{Buf, Gpu, Graph};
use anyhow::Result;
use std::collections::VecDeque;
const D: usize = 1280;
const LAYERS: usize = 12;
const KV_SLOTS: usize = 2 * LAYERS;
const EARLY: usize = 3;
const LATE: usize = 1;
const MAX_PAIRS: usize = 48;
const CACHE_BYTES: usize = 320 << 20;
const SCRATCH_BYTES: usize = 32 << 20;
const MAX_SHARED_FRAMES: usize = 128;
const CONTEXT_PADDING: usize = 9;
const EPS: u64 = 1e-5f32.to_bits() as u64;
pub struct Kv {
    pub text: usize,
    pub speaker: usize,
    pub layers: Vec<(Buf, Buf)>,
}
impl Kv {
    pub fn width(&self) -> usize {
        (self.text + self.speaker + CONTEXT_PADDING).next_multiple_of(16)
    }
}
pub struct Sample {
    pub output: Buf,
    pub retained: bool,
    pub shared_kv: bool,
    pub shared_scratch: [bool; 2],
}
// Per session, fixed addresses for the lifetime of every captured graph.
// Refresh writes BOTH phases before replay, so their K/V cannot alias.
// The phases execute serially and can share all intermediate scratch.
struct Workspace {
    span: usize,
    kv: Buf,
    scratch: Buf,
}
impl Workspace {
    fn span(speaker: usize) -> usize {
        // Allow 24 text tokens even at 128 frames. Shorter audio leaves
        // more room for text. Never truncate a longer input to fit.
        MAX_SHARED_FRAMES + (speaker + CONTEXT_PADDING + 24).next_multiple_of(16)
    }
    fn fits(n: usize, width: usize, span: usize) -> bool {
        (crate::MIN_FRAMES..=MAX_SHARED_FRAMES).contains(&n) && n + width <= span
    }
    fn new(g: &Gpu, span: usize) -> Option<Self> {
        let words = KV_SLOTS * (EARLY + LATE) * span * D;
        let bytes = 2 * words + SCRATCH_BYTES;
        if bytes > CACHE_BYTES {
            return None;
        }
        let buf = g.try_workspace(bytes)?;
        Some(Self {
            span,
            kv: buf.at(0, words),
            scratch: buf.at(words, SCRATCH_BYTES / 2),
        })
    }
    fn bytes(&self) -> usize {
        self.kv.bytes + self.scratch.bytes
    }
    fn offset(span: usize, batch: usize, slot: usize) -> usize {
        let start = if batch == EARLY { 0 } else { KV_SLOTS * EARLY };
        (start + slot * batch) * span * D
    }
    fn slot(&self, batch: usize, slot: usize, len: usize) -> Buf {
        self.kv
            .at(Self::offset(self.span, batch, slot), batch * len * D)
    }
}
struct Phase {
    n: usize,
    b: usize,
    len: usize,
    x: Buf,
    dt: Buf,
    mods: Buf,
    mask: Buf,
    kv: Vec<(Buf, Buf)>,
    cos: Buf,
    sin: Buf,
}
impl Phase {
    fn new(g: &Gpu, n: usize, b: usize, ctx: &Kv, ws: Option<&Workspace>) -> Result<Self> {
        let len = n + ctx.width();
        let mask = g.bf(b * len)?;
        let slot = |i| match ws {
            Some(ws) => Ok(ws.slot(b, i, len)),
            None => g.bf(b * len * D),
        };
        let kv = (0..LAYERS)
            .map(|i| Ok((slot(2 * i)?, slot(2 * i + 1)?)))
            .collect::<Result<Vec<_>>>()?;
        let angle: Vec<_> = (0..n * 32)
            .map(|j| (j / 32) as f32 * 10000f32.powf(-((j % 32) as f32) / 32.))
            .collect();
        let cos = g.floats(&angle.iter().map(|x| x.cos()).collect::<Vec<_>>())?;
        let sin = g.floats(&angle.iter().map(|x| x.sin()).collect::<Vec<_>>())?;
        let x = g.bf(n * 32)?;
        let mods = g.bf(72 * b * D)?;
        let dt = g.bytes(4)?;
        g.zero(&x);
        g.zero(&mods);
        g.zero(&dt);
        let phase = Self {
            n,
            b,
            len,
            x,
            dt,
            mods,
            mask,
            kv,
            cos,
            sin,
        };
        phase.refresh(g, ctx);
        Ok(phase)
    }
    fn refresh(&self, g: &Gpu, ctx: &Kv) {
        let mask = key_mask(self.n, self.b, ctx.text, ctx.speaker, self.len);
        g.write(
            &self.mask,
            &mask
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        // KV storage and mask addresses never change. Clear stale padding too:
        // the value reduction reads even the masked lanes at weight zero.
        for ((k, v), (src_k, src_v)) in self.kv.iter().zip(&ctx.layers) {
            for (to, from) in [(k, src_k), (v, src_v)] {
                assert_eq!(from.n(), (ctx.text + ctx.speaker) * D);
                g.zero(to);
                for i in 0..self.b {
                    g.copy(&to.at((i * self.len + self.n) * D, from.n()), from);
                }
            }
        }
    }
    fn private_bytes(&self, shared_kv: bool) -> usize {
        let fixed = [
            &self.x, &self.dt, &self.mods, &self.mask, &self.cos, &self.sin,
        ]
        .into_iter()
        .map(|v| v.bytes)
        .sum::<usize>();
        if shared_kv {
            return fixed;
        }
        fixed
            + self
                .kv
                .iter()
                .map(|(a, b)| a.bytes + b.bytes)
                .sum::<usize>()
    }
    fn rms(&self, g: &Gpu, x: &Buf, final_norm: bool) -> Result<Buf> {
        let w = if final_norm {
            g.w("out_norm.weight")
        } else {
            &self.mods
        };
        let z = g.bf(x.n())?;
        g.run(
            "rms_rust",
            [self.n * self.b, 1, 1],
            128,
            0,
            &[
                x.p,
                w.p,
                z.p,
                self.n as _,
                self.b as _,
                EPS,
                final_norm as _,
            ],
        );
        Ok(z)
    }
    fn bridge(&self, g: &Gpu, x: &Buf, y: &Buf, j: usize) -> Result<(Buf, Buf)> {
        let width = D * self.b;
        let gate = self.mods.at((j * 3 + 2) * width, width);
        let next = if j == 23 { 0 } else { 3 * (j + 1) * width };
        let z = g.bf(x.n())?;
        let h = g.bf(x.n())?;
        g.run(
            "bridge128",
            [self.n * self.b, 1, 1],
            128,
            0,
            &[
                x.p,
                gate.p,
                y.p,
                self.mods.at(next, width).p,
                self.mods.at(next + width, width).p,
                z.p,
                h.p,
                self.n as _,
                EPS,
            ],
        );
        Ok((z, h))
    }
    fn step(&self, g: &Gpu) -> Result<()> {
        let b = self.b;
        let n = self.n;
        let m = b * n;
        let route = g.dispatch.route(b, n);
        let repeated = g.bf(m * 32)?;
        for i in 0..b {
            g.copy(&repeated.at(i * n * 32, n * 32), &self.x);
        }
        let mut x = g.linear(&repeated, "in_proj", m)?;
        let mut h = self.rms(g, &x, false)?;
        for (i, (key, value)) in self.kv.iter().enumerate() {
            let a = format!("blocks.{i}.attention");
            let f = format!("blocks.{i}.mlp");
            let proj = |s: &str| g.linear(&h, &format!("{a}.{s}"), m);
            let (q, k, v, gate, pitch) = if let Some(op) = route.and_then(|r| r.qkvg.as_ref()) {
                let y = op.run(g, &h, g.w(&format!("{a}.qkvg")), m)?;
                (
                    y.clone(),
                    y.at(D, y.n() - D),
                    y.at(2 * D, y.n() - 2 * D),
                    y,
                    4 * D,
                )
            } else {
                (proj("wq")?, proj("wk")?, proj("wv")?, proj("gate")?, D)
            };
            let qo = g.bf(m * D)?;
            g.run(
                "qkv",
                [n * 5, b, 3],
                128,
                0,
                &[
                    q.p,
                    k.p,
                    v.p,
                    g.w(&format!("{a}.q_norm.weight")).p,
                    g.w(&format!("{a}.k_norm.weight")).p,
                    self.cos.p,
                    self.sin.p,
                    qo.p,
                    key.p,
                    value.p,
                    n as _,
                    pitch as _,
                    self.len as _,
                    EPS,
                ],
            );
            let y = g.attn(&qo, key, value, Some(&self.mask), n, self.len, D, D, false)?;
            let gated = if pitch == D {
                g.point(&gate, &y, 7)?
            } else {
                let z = g.bf(m * D)?;
                g.map("packed_gate", m * D, &[gate.p, y.p, z.p]);
                z
            };
            let output = |op: Option<&crate::tuned::Kernel>, x: &Buf, key: &str| match op {
                Some(kernel) => kernel.run(g, x, g.w(&format!("{key}.weight")), m),
                None => g.linear(x, key, m),
            };
            let y = output(
                route.and_then(|r| r.wo.as_ref()),
                &gated,
                &format!("{a}.wo"),
            )?;
            (x, h) = self.bridge(g, &x, &y, 2 * i)?;
            let hidden = if let Some(op) = route.and_then(|r| r.swiglu.as_ref()) {
                op.run(g, &h, g.w(&format!("{f}.up")), m)?
            } else {
                let u = g.linear(&h, &format!("{f}.w1"), m)?;
                let v = g.linear(&h, &format!("{f}.w3"), m)?;
                g.point(&u, &v, 6)?
            };
            let y = output(
                route.and_then(|r| r.w2.as_ref()),
                &hidden,
                &format!("{f}.w2"),
            )?;
            (x, h) = self.bridge(g, &x, &y, 2 * i + 1)?;
        }
        let v = g.linear(&self.rms(g, &x, true)?, "out_proj", m)?;
        g.run(
            "update",
            [(n * 32).div_ceil(256), 1, 1],
            256,
            0,
            &[self.x.p, v.p, self.dt.p, (n * 32) as _, b as _],
        );
        Ok(())
    }
}
// One owner, one stream. Destroy graph executables before referenced buffers.
struct Captured {
    graph: Graph,
    phase: Phase,
}
struct Pair {
    key: (usize, usize),
    phases: [Captured; 2],
    shared_kv: bool,
    private_bytes: usize,
}
impl Pair {
    fn capture(g: &Gpu, ctx: &Kv, n: usize, ws: Option<&Workspace>) -> Result<Self> {
        let capture = |b| -> Result<Captured> {
            let phase = Phase::new(g, n, b, ctx, ws)?;
            let graph = g.graph(ws.map(|w| &w.scratch), || phase.step(g))?;
            Ok(Captured { graph, phase })
        };
        let phases = [capture(EARLY)?, capture(LATE)?];
        let shared_kv = ws.is_some();
        let private_bytes = phases
            .iter()
            .map(|op| op.graph.private_bytes() + op.phase.private_bytes(shared_kv))
            .sum();
        Ok(Self {
            key: (n, ctx.width()),
            phases,
            shared_kv,
            private_bytes,
        })
    }
}
#[derive(Default)]
pub struct Cache {
    pairs: VecDeque<Pair>,
    workspace: Option<Workspace>,
}
impl Cache {
    fn shared_bytes(&self) -> usize {
        self.workspace.as_ref().map_or(0, Workspace::bytes)
    }
    pub fn bytes(&self) -> usize {
        self.shared_bytes() + self.pairs.iter().map(|p| p.private_bytes).sum::<usize>()
    }
    pub fn len(&self) -> usize {
        self.pairs.len()
    }
    pub fn info(&self, sample: &Sample) -> serde_json::Value {
        serde_json::json!({
            "retained":sample.retained, "shared_kv":sample.shared_kv,
            "shared_scratch":sample.shared_scratch, "shared_bytes":self.shared_bytes(),
            "max_bytes":CACHE_BYTES, "max_pairs":MAX_PAIRS
        })
    }
    // Under byte pressure prefer evicting private graphs. A long request that
    // would flush the conversational working set runs once without admission.
    fn admit(&mut self, pair: &Pair) -> bool {
        let fixed = self.shared_bytes()
            + if pair.shared_kv {
                0
            } else {
                self.pairs
                    .iter()
                    .filter(|p| p.shared_kv)
                    .map(|p| p.private_bytes)
                    .sum()
            };
        if fixed + pair.private_bytes > CACHE_BYTES {
            return false;
        }
        while self.bytes() + pair.private_bytes > CACHE_BYTES {
            let index = self.pairs.iter().position(|p| !p.shared_kv).unwrap_or(0);
            self.pairs.remove(index);
        }
        if self.len() >= MAX_PAIRS {
            self.pairs.pop_front();
        }
        true
    }
    pub fn sample(&mut self, g: &Gpu, ctx: &Kv, n: usize, seed: u64) -> Result<(Sample, bool)> {
        assert_eq!(ctx.layers.len(), LAYERS);
        let key = (n, ctx.width());
        let found = self.pairs.iter().position(|p| p.key == key);
        let transient;
        let (pair, retained) = if let Some(index) = found {
            let entry = self.pairs.remove(index).unwrap();
            for op in &entry.phases {
                op.phase.refresh(g, ctx);
            }
            self.pairs.push_back(entry);
            (self.pairs.back().unwrap(), true)
        } else {
            let span = Workspace::span(ctx.speaker);
            let ws = if Workspace::fits(n, ctx.width(), span) {
                if self.workspace.is_none() {
                    self.workspace = Workspace::new(g, span);
                }
                self.workspace.as_ref()
            } else {
                None
            };
            let entry = Pair::capture(g, ctx, n, ws)?;
            if self.admit(&entry) {
                self.pairs.push_back(entry);
                (self.pairs.back().unwrap(), true)
            } else {
                transient = entry;
                (&transient, false)
            }
        };
        let noise = g.bf(n * 32)?;
        g.map("noise", n * 32, &[noise.p, seed]);
        let mut output = noise.clone();
        for op in &pair.phases {
            let p = &op.phase;
            g.copy(&p.x, &output);
            let bank = g.w(&format!("mods{}", p.b));
            let dt = g.w(&format!("steps{}", p.b));
            for j in 0..20 {
                g.copy(&p.mods, &bank.at(j * p.mods.n(), p.mods.n()));
                g.copy(&p.dt, &dt.at(j * 2, 2));
                op.graph.launch()?;
            }
            output = p.x.clone();
        }
        Ok((
            Sample {
                output,
                retained,
                shared_kv: pair.shared_kv,
                shared_scratch: pair.phases.each_ref().map(|p| p.graph.shared),
            },
            found.is_some(),
        ))
    }
}

pub fn key_mask(n: usize, b: usize, t: usize, sp: usize, len: usize) -> Vec<u16> {
    let mut mask = vec![0xff80u16; b * len];
    for batch in 0..b {
        let row = &mut mask[batch * len..][..len];
        row[..n].fill(0);
        if batch != 1 {
            row[n..n + t].fill(0);
        }
        if batch != 2 {
            row[n + t..n + t + sp].fill(0);
        }
    }
    mask
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_width_depends_on_fixed_speaker_and_never_truncates() {
        assert_eq!(Workspace::span(24), 192);
        assert_eq!(Workspace::span(180), 352);
        assert!(Workspace::fits(128, 224, Workspace::span(180)));
        assert!(!Workspace::fits(128, 240, Workspace::span(180)));
        assert!(Workspace::fits(112, 240, Workspace::span(180)));
        assert!(Workspace::fits(35, 48, 192));
        assert!(Workspace::fits(34, 48, 192));
        assert!(Workspace::fits(13, 48, 192));
        assert!(!Workspace::fits(12, 48, 192));
        assert!(!Workspace::fits(129, 48, 192));
    }
    #[test]
    fn all_kv_slots_are_disjoint_aligned_and_in_bounds() {
        for speaker in [24, 180, 751] {
            let span = Workspace::span(speaker);
            let mut end = 0;
            for b in [EARLY, LATE] {
                for i in 0..KV_SLOTS {
                    let offset = Workspace::offset(span, b, i);
                    assert_eq!(offset, end);
                    assert_eq!(2 * offset % 256, 0);
                    end += b * span * D;
                }
            }
            assert_eq!(end, KV_SLOTS * (EARLY + LATE) * span * D);
            assert!(2 * end + SCRATCH_BYTES < CACHE_BYTES);
        }
    }
    #[test]
    fn drop_only_one_condition() {
        let x = key_mask(2, 3, 3, 4, 16);
        for (b, row) in x.chunks(16).enumerate() {
            for (i, &v) in row.iter().enumerate() {
                let keep =
                    i < 2 || (b != 1 && (2..5).contains(&i)) || (b != 2 && (5..9).contains(&i));
                assert_eq!(v, if keep { 0 } else { 0xff80 });
            }
        }
        assert_eq!(key_mask(2, 1, 3, 4, 16), x[..16]);
    }
}
