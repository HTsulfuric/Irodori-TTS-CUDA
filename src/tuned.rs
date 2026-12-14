//! Offline-selected SM86 kernels. Only compiled-in names and launch dimensions
//! may reach the driver. An external profile can opt into this exact build.
use crate::gpu::{Buf, Gpu};
use serde_json::{Value, json};
use std::{collections::HashMap, path::Path};
#[derive(Clone, Copy, Debug, Default)]
pub enum Mode<'a> {
    #[default]
    Auto,
    Common,
    CommonPtx,
    Profile(&'a Path),
}
pub struct Hardware {
    pub gpu: String,
    pub sm: i32,
    pub sm_count: i32,
    pub driver: i32,
    pub cublas: i32,
    pub cudnn: usize,
    pub jit: bool,
}
impl Hardware {
    pub fn info(&self) -> Value {
        json!({"gpu":self.gpu,"sm":self.sm,"multiprocessors":self.sm_count,
               "driver":self.driver,"cublas":self.cublas,"cudnn":self.cudnn,
               "common_code":if self.jit{"compute_80 PTX"}else{"sm_80 cubin"}})
    }
}
#[derive(Default)]
pub struct Dispatch {
    pub reason: String,
    routes: HashMap<(usize, usize), Route>,
}
#[derive(Default)]
pub struct Route {
    pub qkvg: Option<Kernel>,
    pub wo: Option<Kernel>,
    pub swiglu: Option<Kernel>,
    pub w2: Option<Kernel>,
}
pub struct Kernel {
    name: String,
    bm: usize,
    bn: usize,
    block: usize,
    shared: usize,
    k: usize,
    n: usize,
    out: usize,
}
impl Kernel {
    pub fn run(&self, g: &Gpu, x: &Buf, w: &Buf, rows: usize) -> anyhow::Result<Buf> {
        assert_eq!(x.n(), rows * self.k);
        assert_eq!(w.n(), self.n * self.k);
        let y = g.bf(rows * self.out)?;
        assert_eq!((x.p | w.p | y.p) & 15, 0);
        g.run(
            &self.name,
            [rows.div_ceil(self.bm), self.n.div_ceil(self.bn), 1],
            self.block,
            self.shared,
            &[x.p, w.p, y.p, rows as _],
        );
        Ok(y)
    }
}
impl Route {
    pub fn info(&self) -> Value {
        let name =
            |op: &Option<Kernel>| op.as_ref().map_or("cublas".to_string(), |v| v.name.clone());
        json!({"qkvg":name(&self.qkvg),"wo":name(&self.wo),"swiglu":name(&self.swiglu),"w2":name(&self.w2)})
    }
}
impl Dispatch {
    pub fn enabled(&self) -> bool {
        !self.routes.is_empty()
    }
    pub fn select(g: &mut Gpu, mode: Mode<'_>) -> Self {
        if matches!(mode, Mode::Common | Mode::CommonPtx) {
            return Self {
                reason: "forced_common".into(),
                ..Self::default()
            };
        }
        #[cfg(feature = "sm86")]
        match sm86::load(g, mode) {
            Ok(routes) => Self {
                reason: "matched_rtx3070_rf40".into(),
                routes,
            },
            Err(e) => Self {
                reason: format!("{e:#}"),
                ..Self::default()
            },
        }
        #[cfg(not(feature = "sm86"))]
        {
            let _ = g;
            Self {
                reason: "sm86_not_built".into(),
                ..Self::default()
            }
        }
    }
    pub fn route(&self, b: usize, n: usize) -> Option<&Route> {
        self.routes.get(&(b, n))
    }
    pub fn info(&self, n: usize) -> Value {
        match (self.route(3, n), self.route(1, n)) {
            (Some(a), Some(b)) => {
                json!({"path":"rtx3070","reason":self.reason,"early":a.info(),"late":b.info()})
            }
            _ => {
                json!({"path":"common","reason":if self.enabled(){"frames_outside_13_128"}else{&self.reason}})
            }
        }
    }
}
#[cfg(feature = "sm86")]
mod sm86 {
    use super::*;
    use anyhow::{Context, Result, ensure};
    #[cfg(test)]
    use sha2::{Digest, Sha256};
    const FRAMES: std::ops::RangeInclusive<usize> = crate::MIN_FRAMES..=128;
    const PROFILE: &str = include_str!("../cuda/rtx3070/profile.json");
    const DENSE: &str = include_str!("../cuda/rtx3070/dispatch.json");
    const GLU: &str = include_str!("../cuda/rtx3070/glu.json");
    #[cfg(test)]
    fn sha(data: &[u8]) -> String {
        format!("{:x}", Sha256::digest(data))
    }
    fn check(hw: &Hardware, mode: Mode<'_>) -> Result<()> {
        let cfg: Value = serde_json::from_str(PROFILE)?;
        if let Mode::Profile(path) = mode {
            let f = std::fs::File::open(path).context("profile_missing")?;
            ensure!(
                f.metadata()?.is_file() && f.metadata()?.len() <= 16384,
                "profile_invalid"
            );
            let actual: Value = serde_json::from_reader(f).context("profile_invalid")?;
            ensure!(actual == cfg, "profile_mismatch");
        }
        ensure!(
            cfg["gpu"] == hw.gpu && cfg["sm"] == hw.sm && cfg["multiprocessors"] == hw.sm_count,
            "gpu_mismatch"
        );
        ensure!(
            cfg["cublas"] == hw.cublas && cfg["cudnn"] == hw.cudnn,
            "library_mismatch"
        );
        Ok(())
    }
    fn kernel(g: &mut Gpu, m: u64, name: String, s: &[usize], kind: &str) -> Result<Kernel> {
        ensure!((8..=9).contains(&s.len()), "invalid tile");
        let (bm, bn, wm, wn, stages, k, n) = (s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
        let dims = match kind {
            "qkvg" => (1280, 5120),
            "wo" => (1280, 1280),
            "w2" => (3680, 1280),
            "swiglu" => (1280, 7360),
            _ => anyhow::bail!("unexpected projection"),
        };
        ensure!(
            dims == (k, n)
                && bm > 0
                && bn > 0
                && wm > 0
                && wn > 0
                && bm % wm == 0
                && bn % wn == 0
                && n % bn == 0,
            "bad projection shape"
        );
        let block = bm / wm * (bn / wn) * 32;
        let shared = (bm + bn) * 64 * stages;
        ensure!(block <= 1024 && shared <= 100 * 1024, "invalid launch");
        g.symbol(m, &name, shared)?;
        Ok(Kernel {
            name,
            bm,
            bn,
            block,
            shared,
            k,
            n,
            out: if kind == "swiglu" { n / 2 } else { n },
        })
    }
    pub(super) fn load(g: &mut Gpu, mode: Mode<'_>) -> Result<HashMap<(usize, usize), Route>> {
        check(&g.hardware, mode)?;
        let dense = g.module(include_bytes!(concat!(env!("OUT_DIR"), "/dense.cubin")))?;
        let glu = g.module(include_bytes!(concat!(env!("OUT_DIR"), "/glu.cubin")))?;
        let gate = g.module(include_bytes!(concat!(env!("OUT_DIR"), "/gate96.cubin")))?;
        for name in ["sc96_pack", "sc96_merge", "sc96_gate", "sc96_apply"] {
            g.symbol(gate, name, 0)?;
        }
        let nv = g.module(include_bytes!(concat!(env!("OUT_DIR"), "/nvvm86.cubin")))?;
        // Use the Rust NVVM kernel only for its verified 144-row projection.
        g.silu_table(glu)?;
        let mut table = HashMap::<_, Route>::new();
        let indexed: Value = serde_json::from_str(DENSE)?;
        let rows: Vec<(usize, usize, String, String)> =
            serde_json::from_value(indexed["rows"].clone())?;
        for (b, f, op, name) in rows {
            ensure!(matches!(b, 1 | 3) && FRAMES.contains(&f), "dense index");
            let route = table.entry((b, f)).or_default();
            let spec = name
                .strip_prefix("proj_")
                .context("kernel name")?
                .split('_')
                .map(str::parse)
                .collect::<Result<Vec<usize>, _>>()?;
            let slot = match op.as_str() {
                "qkvg" => &mut route.qkvg,
                "wo" => &mut route.wo,
                "w2" => &mut route.w2,
                _ => anyhow::bail!("bad dense op"),
            };
            ensure!(slot.is_none(), "duplicate dense op");
            *slot = Some(if (b, f, op.as_str()) == (3, 48, "qkvg") {
                ensure!(
                    spec == [48, 64, 48, 32, 2, 1280, 5120, 0, 5],
                    "unexpected QKVG configuration"
                );
                kernel(g, nv, "q_rust".into(), &spec, &op)?
            } else {
                kernel(g, dense, name, &spec, &op)?
            });
        }
        let indexed: Value = serde_json::from_str(GLU)?;
        let rows: Vec<(usize, usize, Vec<usize>)> =
            serde_json::from_value(indexed["rows"].clone())?;
        for (b, f, spec) in rows {
            let route = table.get_mut(&(b, f)).context("no dense route")?;
            ensure!(route.swiglu.is_none(), "duplicate fused op");
            let name = "swiglu_".to_owned()
                + &spec
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join("_");
            route.swiglu = Some(kernel(g, glu, name, &spec, "swiglu")?);
        }
        ensure!(
            table.len() == 2 * FRAMES.count()
                && table
                    .values()
                    .all(|v| v.qkvg.is_some() && v.swiglu.is_some()),
            "incomplete routes"
        );
        Ok(table)
    }
    #[test]
    fn complete_phase_pairs() {
        use std::collections::BTreeSet;
        let expected: BTreeSet<_> = FRAMES.flat_map(|n| [(1, n), (3, n)]).collect();
        for (source, kind) in [(DENSE, Some("qkvg")), (GLU, None)] {
            let data: Value = serde_json::from_str(source).unwrap();
            let pairs: Vec<_> = data["rows"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|row| kind.is_none() || row[2].as_str() == kind)
                .map(|row| {
                    (
                        row[0].as_u64().unwrap() as usize,
                        row[1].as_u64().unwrap() as usize,
                    )
                })
                .collect();
            assert_eq!(pairs.len(), expected.len());
            assert_eq!(pairs.into_iter().collect::<BTreeSet<_>>(), expected);
        }
    }
    #[test]
    fn compatibility_checks() {
        let mut hw = Hardware {
            gpu: "NVIDIA GeForce RTX 3070".into(),
            sm: 86,
            sm_count: 46,
            driver: 13000,
            cudnn: 91002,
            cublas: 120804,
            jit: false,
        };
        check(&hw, Mode::Auto).unwrap();
        let cfg: Value = serde_json::from_str(PROFILE).unwrap();
        assert_eq!(cfg["dispatch_sha256"], sha(DENSE.as_bytes()));
        assert_eq!(cfg["glu_sha256"], sha(GLU.as_bytes()));
        hw.cublas += 1;
        assert_eq!(
            check(&hw, Mode::Auto).unwrap_err().to_string(),
            "library_mismatch"
        );
        hw.sm = 89;
        assert_eq!(
            check(&hw, Mode::Auto).unwrap_err().to_string(),
            "gpu_mismatch"
        );
    }
}
