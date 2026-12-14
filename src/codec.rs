use crate::gpu::{Buf, Gpu};
use anyhow::{Result, ensure};
struct Codec<'a> {
    g: &'a Gpu,
    tag: &'static str,
    ci: usize,
    ai: usize,
    channels: usize,
}
impl Codec<'_> {
    fn conv(&mut self, x: &Buf, stride: usize, dilation: usize) -> Result<Buf> {
        let g = self.g;
        let w = g.w(&format!("{}.w{}", self.tag, self.ci));
        let b = g.w(&format!("{}.b{}", self.tag, self.ci));
        self.ci += 1;
        let k = w.n() / (b.n() * self.channels);
        let raw = g.conv(
            x,
            w,
            self.channels,
            b.n(),
            1,
            k,
            stride,
            dilation,
            self.tag == "dec" && stride > 1,
        )?;
        self.channels = b.n();
        let y = g.bf(raw.n())?;
        g.map("act", y.n(), &[raw.p, b.p, y.p, (y.n() / b.n()) as _, 1]);
        Ok(y)
    }
    fn snake(&mut self, x: &Buf) -> Result<Buf> {
        let alpha = self.g.w(&format!("{}.act{}", self.tag, self.ai));
        self.ai += 1;
        assert_eq!(alpha.n(), self.channels);
        let y = self.g.bf(x.n())?;
        self.g.map(
            "act",
            y.n(),
            &[x.p, alpha.p, y.p, (x.n() / alpha.n()) as _, 0],
        );
        Ok(y)
    }
    fn res(&mut self, mut x: Buf) -> Result<Buf> {
        for dil in [1, 3, 9] {
            let u = self.snake(&x)?;
            let u = self.conv(&u, 1, dil)?;
            let u = self.snake(&u)?;
            let u = self.conv(&u, 1, 1)?;
            ensure!(u.n() == x.n());
            x = self.g.point(&x, &u, 0)?;
        }
        Ok(x)
    }
}
pub fn decode_host(g: &Gpu, z: Vec<f32>) -> Result<Vec<f32>> {
    let n = z.len() / 32;
    ensure!(n > 0 && n * 32 == z.len());
    let mut net = Codec {
        g,
        tag: "dec",
        ci: 0,
        ai: 0,
        channels: 32,
    };
    let mut x = vec![0f32; z.len()];
    for (i, v) in z.into_iter().enumerate() {
        x[(i % 32) * n + i / 32] = v;
    }
    let x = net.conv(&g.bf_in(&x)?, 1, 1)?;
    let mut x = net.conv(&x, 1, 1)?;
    for stride in [12, 10, 8, 2] {
        let h = net.snake(&x)?;
        let y = net.conv(&h, stride, 1)?;
        x = net.res(y)?;
    }
    let h = net.snake(&x)?;
    let y = net.conv(&h, 1, 1)?;
    ensure!(net.ci == 31 && net.ai == 29 && y.n() == n * 1920);
    let out = g.bf_out(&g.point(&y, &y, 3)?);
    ensure!(out.iter().all(|v| v.is_finite()), "invalid DAC signal");
    Ok(out)
}
pub fn encode(g: &Gpu, wav: &[f32]) -> Result<Vec<f32>> {
    let mut net = Codec {
        g,
        tag: "enc",
        ci: 0,
        ai: 0,
        channels: 1,
    };
    let n = wav.len().div_ceil(1920);
    let mut padded = wav.to_vec();
    for i in 0..n * 1920 - wav.len() {
        padded.push(wav[wav.len() - 2 - i]);
    }
    let mut x = net.conv(&g.bf_in(&padded)?, 1, 1)?;
    for stride in [2, 8, 10, 12] {
        x = net.res(x)?;
        let h = net.snake(&x)?;
        x = net.conv(&h, stride, 1)?;
    }
    let h = net.snake(&x)?;
    let u = net.conv(&h, 1, 1)?;
    let h = net.conv(&u, 1, 1)?;
    ensure!(h.n() == n * 64 && net.ci == 31 && net.ai == 29);
    let x = g.bf_out(&h);
    Ok((0..n * 32).map(|i| x[(i % 32) * n + i / 32]).collect())
}
