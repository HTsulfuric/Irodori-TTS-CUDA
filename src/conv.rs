// cuDNN NCHW convolution. The 1-D codec uses a singleton height.
use crate::gpu::{Buf, Gpu};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
type H = u64;
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Perf {
    algo: i32,
    status: i32,
    time: f32,
    memory: usize,
    det: i32,
    math: i32,
    reserved: [i32; 3],
}
#[link(name = "cudnn")]
unsafe extern "C" {
    fn cudnnCreateTensorDescriptor(h: *mut H) -> i32;
    fn cudnnCreateFilterDescriptor(h: *mut H) -> i32;
    fn cudnnCreateConvolutionDescriptor(h: *mut H) -> i32;
    fn cudnnSetTensor4dDescriptor(h: H, fmt: i32, dt: i32, n: i32, c: i32, y: i32, x: i32) -> i32;
    fn cudnnSetFilter4dDescriptor(h: H, dt: i32, fmt: i32, k: i32, c: i32, y: i32, x: i32) -> i32;
    fn cudnnSetConvolution2dDescriptor(
        h: H,
        ph: i32,
        pw: i32,
        sh: i32,
        sw: i32,
        dh: i32,
        dw: i32,
        mode: i32,
        dt: i32,
    ) -> i32;
    fn cudnnSetConvolutionMathType(h: H, ty: i32) -> i32;
    fn cudnnGetConvolutionForwardAlgorithm_v7(
        h: H,
        x: H,
        w: H,
        c: H,
        y: H,
        n: i32,
        out: *mut i32,
        p: *mut Perf,
    ) -> i32;
    fn cudnnGetConvolutionBackwardDataAlgorithm_v7(
        h: H,
        w: H,
        x: H,
        c: H,
        y: H,
        n: i32,
        out: *mut i32,
        p: *mut Perf,
    ) -> i32;
    fn cudnnConvolutionForward(
        h: H,
        alpha: *const f32,
        xd: H,
        x: H,
        wd: H,
        w: H,
        c: H,
        algo: i32,
        ws: H,
        sz: usize,
        beta: *const f32,
        yd: H,
        y: H,
    ) -> i32;
    fn cudnnConvolutionBackwardData(
        h: H,
        alpha: *const f32,
        wd: H,
        w: H,
        xd: H,
        x: H,
        c: H,
        algo: i32,
        ws: H,
        sz: usize,
        beta: *const f32,
        yd: H,
        y: H,
    ) -> i32;
    fn cudnnDestroyTensorDescriptor(h: H) -> i32;
    fn cudnnDestroyFilterDescriptor(h: H) -> i32;
    fn cudnnDestroyConvolutionDescriptor(h: H) -> i32;
}
#[derive(Default)]
struct Descriptors {
    xd: H,
    wd: H,
    cd: H,
    yd: H,
}
impl Drop for Descriptors {
    fn drop(&mut self) {
        unsafe {
            if self.xd != 0 {
                cudnnDestroyTensorDescriptor(self.xd);
            }
            if self.yd != 0 {
                cudnnDestroyTensorDescriptor(self.yd);
            }
            if self.wd != 0 {
                cudnnDestroyFilterDescriptor(self.wd);
            }
            if self.cd != 0 {
                cudnnDestroyConvolutionDescriptor(self.cd);
            }
        }
    }
}

// The NCHW layout, single batch/group, cross-correlation, FP32 accumulation
// and workspace policy are fixed. All varying descriptor fields are keyed.
// The device, library version and cuDNN handle belong to the owning Gpu.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Shape {
    ic: i32,
    oc: i32,
    height: i32,
    width: i32,
    out_width: i32,
    kh: i32,
    kw: i32,
    pad: i32,
    stride: i32,
    dilation: i32,
    dtype: i32,
    transposed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Algorithm {
    id: i32,
    math: i32,
    workspace: usize,
}
impl Algorithm {
    fn select(candidates: &[Perf]) -> Result<Self> {
        let p = candidates
            .iter()
            .find(|p| p.status == 0 && p.memory <= 256 << 20 && p.det == 1)
            .context("no deterministic cuDNN algorithm within the workspace limit")?;
        Ok(Self {
            id: p.algo,
            math: p.math,
            workspace: p.memory,
        })
    }
}

// A shape miss can involve an expensive host-side v7 query. Keep scalar
// results only. Buffers, descriptors and device pointers never cross calls.
const MAX_ALGORITHMS: usize = 2048;
#[derive(Default)]
struct Counters {
    hits: u32,
    queries: u32,
    evictions: u32,
    retries: u32,
}
#[derive(Default)]
pub(super) struct AlgorithmCache {
    entries: HashMap<Shape, (Algorithm, u64)>,
    clock: u64,
    counts: Counters,
}
impl AlgorithmCache {
    pub(super) fn begin_request(&mut self) {
        self.counts = Counters::default();
    }
    pub(super) fn info(&self) -> serde_json::Value {
        let c = &self.counts;
        serde_json::json!({
            "entries":self.entries.len(), "capacity":MAX_ALGORITHMS,
            "hits":c.hits, "queries":c.queries, "evictions":c.evictions, "retries":c.retries
        })
    }

    fn execute(
        &mut self,
        key: Shape,
        query: impl FnOnce() -> Result<Algorithm>,
        mut launch: impl FnMut(Algorithm) -> Result<i32>,
    ) -> Result<()> {
        self.clock += 1;
        if let Some((algo, last)) = self.entries.get_mut(&key) {
            let status = launch(*algo)?;
            if status == 0 {
                *last = self.clock;
                self.counts.hits += 1;
                return Ok(());
            }
            self.entries.remove(&key);
            // cuDNN 9: re-query once for a rejected configuration, never
            // replay a device execution failure or an internal error.
            ensure!(
                status == 2000 || (3000..4000).contains(&status),
                "cached cuDNN convolution failed ({status}) for {key:?}"
            );
            self.counts.retries += 1;
        }

        self.counts.queries += 1;
        let algo = query()?;
        let status = launch(algo)?;
        ensure!(
            status == 0,
            "cuDNN convolution failed ({status}) for {key:?}"
        );
        // Keep hits O(1). Scan only on a full-cache miss, after success.
        if self.entries.len() == MAX_ALGORITHMS {
            let oldest = *self
                .entries
                .iter()
                .min_by_key(|(_, (_, last))| *last)
                .unwrap()
                .0;
            self.entries.remove(&oldest);
            self.counts.evictions += 1;
        }
        self.entries.insert(key, (algo, self.clock));
        Ok(())
    }
}

fn check(status: i32, operation: &str) -> Result<()> {
    ensure!(status == 0, "{operation} failed (cuDNN status {status})");
    Ok(())
}
impl Descriptors {
    fn new(s: Shape) -> Result<Self> {
        let mut d = Self::default();
        unsafe {
            check(
                cudnnCreateTensorDescriptor(&mut d.xd),
                "create input descriptor",
            )?;
            check(
                cudnnCreateTensorDescriptor(&mut d.yd),
                "create output descriptor",
            )?;
            check(
                cudnnCreateFilterDescriptor(&mut d.wd),
                "create filter descriptor",
            )?;
            check(
                cudnnCreateConvolutionDescriptor(&mut d.cd),
                "create convolution descriptor",
            )?;
            check(
                cudnnSetTensor4dDescriptor(d.xd, 0, s.dtype, 1, s.ic, s.height, s.width),
                "set input descriptor",
            )?;
            check(
                cudnnSetTensor4dDescriptor(d.yd, 0, s.dtype, 1, s.oc, s.height, s.out_width),
                "set output descriptor",
            )?;
            let (a, b) = if s.transposed {
                (s.ic, s.oc)
            } else {
                (s.oc, s.ic)
            };
            check(
                cudnnSetFilter4dDescriptor(d.wd, s.dtype, 0, a, b, s.kh, s.kw),
                "set filter descriptor",
            )?;
            check(
                cudnnSetConvolution2dDescriptor(
                    d.cd,
                    s.kh / 2,
                    s.pad,
                    1,
                    s.stride,
                    1,
                    s.dilation,
                    1,
                    0,
                ),
                "set convolution descriptor",
            )?;
        }
        Ok(d)
    }

    fn query(&self, handle: H, s: Shape) -> Result<Algorithm> {
        let Self { xd, wd, cd, yd } = *self;
        let mut candidates = [Perf::default(); 16];
        let mut count = 0;
        let limit = candidates.len() as i32;
        unsafe {
            // A rejected cached algorithm can leave its math type on cd.
            check(
                cudnnSetConvolutionMathType(cd, if s.dtype == 0 { 0 } else { 1 }),
                "set query math type",
            )?;
            let status = if s.transposed {
                cudnnGetConvolutionBackwardDataAlgorithm_v7(
                    handle,
                    wd,
                    xd,
                    cd,
                    yd,
                    limit,
                    &mut count,
                    candidates.as_mut_ptr(),
                )
            } else {
                cudnnGetConvolutionForwardAlgorithm_v7(
                    handle,
                    xd,
                    wd,
                    cd,
                    yd,
                    limit,
                    &mut count,
                    candidates.as_mut_ptr(),
                )
            };
            check(status, "query convolution algorithms")?;
        }
        ensure!(
            (0..=limit).contains(&count),
            "invalid cuDNN algorithm count"
        );
        Algorithm::select(&candidates[..count as usize])
    }

    fn launch(
        &self,
        g: &Gpu,
        x: &Buf,
        w: &Buf,
        y: &Buf,
        transposed: bool,
        a: Algorithm,
    ) -> Result<i32> {
        let Self { xd, wd, cd, yd } = *self;
        unsafe {
            let status = cudnnSetConvolutionMathType(cd, a.math);
            if status != 0 {
                return Ok(status);
            }
            let ws = g.bytes(a.workspace.max(1))?;
            Ok(if transposed {
                cudnnConvolutionBackwardData(
                    g.dnn,
                    &1.,
                    wd,
                    w.p,
                    xd,
                    x.p,
                    cd,
                    a.id,
                    ws.p,
                    a.workspace,
                    &0.,
                    yd,
                    y.p,
                )
            } else {
                cudnnConvolutionForward(
                    g.dnn,
                    &1.,
                    xd,
                    x.p,
                    wd,
                    w.p,
                    cd,
                    a.id,
                    ws.p,
                    a.workspace,
                    &0.,
                    yd,
                    y.p,
                )
            })
        }
    }
}
impl Gpu {
    #[allow(clippy::too_many_arguments)] // The convolution descriptor is shared by the codec and watermark.
    pub fn conv(
        &self,
        x: &Buf,
        w: &Buf,
        ic: usize,
        oc: usize,
        height: usize,
        k: usize,
        stride: usize,
        dil: usize,
        transposed: bool,
    ) -> Result<Buf> {
        let sinc = stride == 160 || stride == 147;
        let sc = height != 1 || sinc;
        let size = if sc { 4 } else { 2 };
        let dt = if sc { 0 } else { 9 };
        let width = x.bytes / (size * ic * height);
        let kh = if height != 1 { k } else { 1 };
        let pad = if sinc {
            0
        } else if stride == 1 {
            k / 2 * dil
        } else {
            stride / 2
        };
        ensure!(
            width > 0
                && width * height * ic * size == x.bytes
                && w.bytes == size * k * kh * oc * ic,
            "bad convolution shape"
        );
        let out_width = if transposed {
            (width - 1) * stride + k - 2 * pad
        } else {
            (width + 2 * pad - dil * (k - 1) - 1) / stride + 1
        };
        let y = self.bytes(size * height * out_width * oc)?;
        let shape = Shape {
            ic: ic.try_into()?,
            oc: oc.try_into()?,
            height: height.try_into()?,
            width: width.try_into()?,
            out_width: out_width.try_into()?,
            kh: kh.try_into()?,
            kw: k.try_into()?,
            pad: pad.try_into()?,
            stride: stride.try_into()?,
            dilation: dil.try_into()?,
            dtype: dt,
            transposed,
        };
        let d = Descriptors::new(shape)?;
        self.conv_cache.borrow_mut().execute(
            shape,
            || d.query(self.dnn, shape),
            |a| d.launch(self, x, w, &y, transposed, a),
        )?;
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: Shape = Shape {
        ic: 32,
        oc: 64,
        height: 1,
        width: 48,
        out_width: 48,
        kh: 1,
        kw: 3,
        pad: 1,
        stride: 1,
        dilation: 1,
        dtype: 9,
        transposed: false,
    };
    const A: Algorithm = Algorithm {
        id: 2,
        math: 1,
        workspace: 4096,
    };

    #[test]
    fn deterministic_selection_and_workspace_limit() {
        let p = Perf {
            algo: 2,
            det: 1,
            math: 1,
            memory: 4096,
            ..Perf::default()
        };
        let candidates = [
            Perf { status: 3000, ..p },
            Perf { det: 0, ..p },
            Perf {
                memory: (256 << 20) + 1,
                ..p
            },
            p,
            Perf { algo: 7, ..p },
        ];
        assert!(Algorithm::select(&candidates[..3]).is_err());
        assert_eq!(Algorithm::select(&candidates).unwrap(), A);
        assert!(
            Algorithm::select(&[Perf {
                memory: 256 << 20,
                ..p
            }])
            .is_ok()
        );
    }

    fn insert(c: &mut AlgorithmCache, key: Shape) {
        c.execute(
            key,
            || Ok(A),
            |a| {
                assert_eq!(a, A);
                Ok(0)
            },
        )
        .unwrap();
    }

    #[test]
    fn session_scoped_hits_and_distinct_descriptors() {
        let mut c = AlgorithmCache::default();
        insert(&mut c, KEY);
        for key in [
            Shape { ic: 16, ..KEY },
            Shape { oc: 32, ..KEY },
            Shape {
                height: 2049,
                ..KEY
            },
            Shape { width: 49, ..KEY },
            Shape {
                out_width: 47,
                ..KEY
            },
            Shape { kh: 3, ..KEY },
            Shape { kw: 5, ..KEY },
            Shape { pad: 2, ..KEY },
            Shape { stride: 2, ..KEY },
            Shape { dilation: 3, ..KEY },
            Shape { dtype: 0, ..KEY },
            Shape {
                transposed: true,
                ..KEY
            },
        ] {
            insert(&mut c, key);
        }
        assert_eq!(c.counts.queries, 13);
        c.begin_request();
        c.execute(
            KEY,
            || panic!("unexpected query"),
            |plan| {
                assert_eq!(plan, A);
                Ok(0)
            },
        )
        .unwrap();
        assert_eq!(
            (c.counts.hits, c.counts.queries, c.entries.len()),
            (1, 0, 13)
        );
        let mut other = AlgorithmCache::default();
        insert(&mut other, KEY);
        assert_eq!(other.counts.queries, 1);
    }

    #[test]
    fn eviction_keeps_recent_hits_and_ignores_failures() {
        let mut c = AlgorithmCache::default();
        let key = |width| Shape { width, ..KEY };
        for w in 1..=MAX_ALGORITHMS as i32 {
            insert(&mut c, key(w));
        }
        insert(&mut c, key(1));
        let new_key = key(5000);
        assert!(c.execute(new_key, || Ok(A), |_| Ok(3000)).is_err());
        assert_eq!(c.counts.evictions, 0);
        insert(&mut c, new_key);
        assert_eq!(c.entries.len(), MAX_ALGORITHMS);
        assert_eq!(c.counts.evictions, 1);
        assert!(c.entries.contains_key(&key(1)) && c.entries.contains_key(&new_key));
        assert!(!c.entries.contains_key(&key(2)));
    }

    #[test]
    fn rejected_hit_queries_once_and_replaces_only_after_success() {
        let mut c = AlgorithmCache::default();
        insert(&mut c, KEY);
        c.begin_request();
        let next = Algorithm { id: 4, ..A };
        let mut attempts = vec![];
        c.execute(
            KEY,
            || Ok(next),
            |a| {
                attempts.push(a);
                Ok(if a == A { 3002 } else { 0 })
            },
        )
        .unwrap();
        assert_eq!(attempts, [A, next]);
        assert_eq!(
            (c.counts.queries, c.counts.retries, c.counts.hits),
            (1, 1, 0)
        );
        assert_eq!(c.entries[&KEY].0, next);
        assert!(c.execute(KEY, || Ok(next), |_| Ok(2000)).is_err());
        assert_eq!((c.counts.queries, c.counts.retries), (2, 2));
        assert!(c.entries.is_empty());
    }

    #[test]
    fn workspace_oom_does_not_invalidate_or_retry_a_cached_plan() {
        let mut c = AlgorithmCache::default();
        insert(&mut c, KEY);
        c.begin_request();
        let err = c
            .execute(
                KEY,
                || panic!("do not re-query on memory pressure"),
                |_| {
                    Err(crate::OutOfMemory {
                        operation: "buffer allocation",
                        bytes: Some(A.workspace),
                    }
                    .into())
                },
            )
            .unwrap_err();
        assert!(err.is::<crate::OutOfMemory>());
        assert_eq!(c.entries[&KEY].0, A);
        assert_eq!((c.counts.retries, c.counts.hits), (0, 0));
        c.execute(KEY, || panic!("plan should remain valid"), |_| Ok(0))
            .unwrap();
        assert_eq!(c.counts.hits, 1);
    }

    #[test]
    fn failed_query_or_execution_cannot_poison_cache() {
        let mut c = AlgorithmCache::default();
        assert!(
            c.execute(KEY, || anyhow::bail!("query failed"), |_| panic!())
                .is_err()
        );
        assert!(c.entries.is_empty());
        insert(&mut c, KEY);
        let err = c
            .execute(
                KEY,
                || panic!("must not replay device failure"),
                |_| Ok(5000),
            )
            .unwrap_err();
        assert!(err.to_string().contains("5000"));
        assert!(c.entries.is_empty());
        insert(&mut c, KEY);
        assert!(
            c.execute(KEY, || anyhow::bail!("query failed"), |_| Ok(3000))
                .is_err()
        );
        assert!(c.entries.is_empty());
    }
}
