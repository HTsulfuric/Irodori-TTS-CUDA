//! One nonblocking stream per session. All allocations, frees, BLAS, DNN and
//! graph launches use that stream. Capture retains scratch until graph deletion.
use crate::tuned::{Dispatch, Hardware, Mode};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CString, c_void},
    path::Path,
    rc::Rc,
};
type Handle = u64;
type Status = i32;
#[link(name = "cuda")]
unsafe extern "C" {
    fn cuDeviceGetMemPool(pool: *mut Handle, device: i32) -> Status;
    fn cuMemPoolCreate(pool: *mut Handle, props: *const PoolProps) -> Status;
    fn cuMemPoolDestroy(pool: Handle) -> Status;
    fn cuMemPoolTrimTo(pool: Handle, keep: usize) -> Status;
    fn cuMemAllocFromPoolAsync(ptr: *mut u64, size: usize, pool: Handle, s: Handle) -> Status;
    fn cuMemPoolSetAttribute(pool: Handle, attr: i32, value: *const u64) -> Status;
    fn cuMemPoolGetAttribute(pool: Handle, attr: i32, value: *mut u64) -> Status;
    fn cuInit(flags: u32) -> Status;
    fn cuDevicePrimaryCtxRetain(ctx: *mut Handle, device: i32) -> Status;
    fn cuDevicePrimaryCtxRelease_v2(device: i32) -> Status;
    fn cuCtxSetCurrent(ctx: Handle) -> Status;
    fn cuDeviceGetAttribute(val: *mut i32, attr: i32, dev: i32) -> Status;
    fn cuDeviceGetName(name: *mut i8, len: i32, dev: i32) -> Status;
    fn cuDriverGetVersion(v: *mut i32) -> Status;
    #[cfg(feature = "sm86")]
    fn cuModuleGetGlobal_v2(
        p: *mut u64,
        bytes: *mut usize,
        module: Handle,
        name: *const i8,
    ) -> Status;
    fn cuFuncSetAttribute(f: Handle, attr: i32, val: i32) -> Status;
    fn cuStreamCreate(s: *mut Handle, flags: u32) -> Status;
    fn cuStreamDestroy_v2(s: Handle) -> Status;
    fn cuStreamSynchronize(s: Handle) -> Status;
    fn cuMemFreeAsync(ptr: u64, s: Handle) -> Status;
    fn cuMemsetD8Async(ptr: u64, val: u8, size: usize, s: Handle) -> Status;
    fn cuMemcpyDtoDAsync_v2(to: u64, from: u64, size: usize, s: Handle) -> Status;
    fn cuMemcpyHtoDAsync_v2(to: u64, from: *const u8, size: usize, s: Handle) -> Status;
    fn cuMemcpyDtoHAsync_v2(to: *mut u8, from: u64, size: usize, s: Handle) -> Status;
    fn cuModuleLoadData(m: *mut Handle, data: *const u8) -> Status;
    fn cuModuleGetFunction(f: *mut Handle, m: Handle, name: *const i8) -> Status;
    fn cuModuleUnload(m: Handle) -> Status;
    fn cuLaunchKernel(
        f: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        sm: u32,
        s: Handle,
        args: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> Status;
    fn cuStreamBeginCapture_v2(s: Handle, mode: i32) -> Status;
    fn cuStreamEndCapture(s: Handle, g: *mut Handle) -> Status;
    fn cuGraphInstantiateWithFlags(exec: *mut Handle, g: Handle, flags: u64) -> Status;
    fn cuGraphDestroy(g: Handle) -> Status;
    fn cuGraphExecDestroy(g: Handle) -> Status;
    fn cuGraphLaunch(g: Handle, s: Handle) -> Status;
}
#[link(name = "cublas")]
unsafe extern "C" {
    fn cublasGetVersion_v2(h: Handle, v: *mut i32) -> Status;
    fn cublasCreate_v2(h: *mut Handle) -> Status;
    fn cublasDestroy_v2(h: Handle) -> Status;
    fn cublasSetStream_v2(h: Handle, s: Handle) -> Status;
    fn cublasGemmEx(
        h: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f32,
        a: u64,
        at: i32,
        lda: i32,
        b: u64,
        bt: i32,
        ldb: i32,
        beta: *const f32,
        c: u64,
        ct: i32,
        ldc: i32,
        compute: i32,
        algo: i32,
    ) -> Status;
}
#[link(name = "cudnn")]
unsafe extern "C" {
    fn cudnnGetVersion() -> usize;
    fn cudnnCreate(h: *mut Handle) -> Status;
    fn cudnnSetStream(h: Handle, s: Handle) -> Status;
    fn cudnnDestroy(h: Handle) -> Status;
}
#[track_caller]
pub fn ok(v: i32) {
    assert_eq!(v, 0, "CUDA operation failed ({v})");
}
const CUDA_ERROR_OUT_OF_MEMORY: Status = 2;

/// A synchronous allocation failure. Other CUDA faults remain fatal.
#[derive(Debug)]
pub struct OutOfMemory {
    pub operation: &'static str,
    pub bytes: Option<usize>,
}
impl std::fmt::Display for OutOfMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GPU out of memory during {}", self.operation)?;
        if let Some(n) = self.bytes {
            write!(f, " ({n} bytes)")?;
        }
        Ok(())
    }
}
impl std::error::Error for OutOfMemory {}

fn allocation_status(status: Status, operation: &'static str, bytes: Option<usize>) -> Result<()> {
    if status == CUDA_ERROR_OUT_OF_MEMORY {
        return Err(OutOfMemory { operation, bytes }.into());
    }
    ok(status);
    Ok(())
}

// CUmemPoolProps_v1 on Linux x86-64. No IPC handles or special usage flags.
#[repr(C)]
struct PoolProps {
    alloc_type: i32,
    handle_types: i32,
    location_type: i32,
    device: i32,
    win32_attributes: usize,
    max_size: usize,
    usage: u16,
    reserved: [u8; 54],
}
const _: () = assert!(size_of::<PoolProps>() == 88);

fn retention(value: Option<&str>) -> Result<u64> {
    value
        .unwrap_or("0")
        .parse::<u64>()
        .context("KEEP_MIB must be an integer")?
        .checked_mul(1 << 20)
        .context("KEEP_MIB overflow")
}

// A positive retention setting belongs to this stream alone. Never change
// the default pool or trim allocations belonging to another CUDA client.
pub struct Stream {
    pub handle: Handle,
    pool: Handle,
    private_pool: bool,
}
impl Stream {
    fn new(keep: u64) -> Result<Self> {
        let mut ctx = 0;
        unsafe {
            ok(cuDevicePrimaryCtxRetain(&mut ctx, 0));
            let mut stream = Self {
                handle: 0,
                pool: 0,
                private_pool: keep > 0,
            };
            ok(cuCtxSetCurrent(ctx));
            allocation_status(cuStreamCreate(&mut stream.handle, 1), "stream setup", None)?;
            if keep == 0 {
                ok(cuDeviceGetMemPool(&mut stream.pool, 0));
            } else {
                let props = PoolProps {
                    alloc_type: 1,
                    handle_types: 0,
                    location_type: 1,
                    device: 0,
                    win32_attributes: 0,
                    max_size: 0,
                    usage: 0,
                    reserved: [0; 54],
                };
                allocation_status(
                    cuMemPoolCreate(&mut stream.pool, &props),
                    "pool creation",
                    None,
                )?;
                ok(cuMemPoolSetAttribute(stream.pool, 4, &keep));
            }
            Ok(stream)
        }
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        unsafe {
            if self.handle != 0 {
                cuStreamSynchronize(self.handle);
                cuStreamDestroy_v2(self.handle);
            }
            if self.private_pool && self.pool != 0 {
                cuMemPoolDestroy(self.pool);
            }
            cuDevicePrimaryCtxRelease_v2(0);
        }
    }
}
struct Allocation(u64, Rc<Stream>);
impl Drop for Allocation {
    fn drop(&mut self) {
        unsafe {
            cuMemFreeAsync(self.0, self.1.handle);
        }
    }
}
#[derive(Clone)]
pub struct Buf {
    _owner: Rc<Allocation>,
    pub p: u64,
    pub bytes: usize,
}
impl Buf {
    pub fn n(&self) -> usize {
        self.bytes / 2
    }
    pub fn at(&self, offset: usize, n: usize) -> Self {
        assert!(offset <= self.n() && n <= self.n() - offset);
        Self {
            p: self.p + (2 * offset) as u64,
            bytes: 2 * n,
            _owner: self._owner.clone(),
        }
    }
}
pub struct Gpu {
    pub stream: Rc<Stream>,
    pub dnn: u64,
    pub(super) conv_cache: RefCell<crate::conv::AlgorithmCache>,
    blas: u64,
    mods: Vec<u64>,
    pub dispatch: Dispatch,
    pub hardware: Hardware,
    funcs: HashMap<String, u64>,
    weights: HashMap<String, Buf>,
    capture: RefCell<Option<Recording>>,
    replay: RefCell<Option<std::vec::IntoIter<Buf>>>,
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            cuStreamSynchronize(self.stream.handle);
            for &m in &self.mods {
                if m != 0 {
                    cuModuleUnload(m);
                }
            }
            cudnnDestroy(self.dnn);
            cublasDestroy_v2(self.blas);
        }
    }
}
impl Gpu {
    pub(super) fn context(mode: Mode<'_>) -> Result<Self> {
        let (mut major, mut minor, mut sm_count, mut driver, mut cublas) = (0, 0, 0, 0, 0);
        let mut name = [0i8; 128];
        let (mut blas, mut dnn) = (0, 0);
        let keep = retention(std::env::var("KEEP_MIB").ok().as_deref())?;
        let stream;
        unsafe {
            ok(cuInit(0));

            ok(cuDeviceGetAttribute(&mut major, 75, 0));
            ensure!(major >= 8, "SM80 or later required");
            ok(cuDeviceGetAttribute(&mut minor, 76, 0));
            ok(cuDeviceGetAttribute(&mut sm_count, 16, 0));
            ok(cuDeviceGetName(name.as_mut_ptr(), name.len() as i32, 0));
            ok(cuDriverGetVersion(&mut driver));
            stream = Stream::new(keep)?;
            let s = stream.handle;
            ok(cublasCreate_v2(&mut blas));
            ok(cublasGetVersion_v2(blas, &mut cublas));
            ok(cublasSetStream_v2(blas, s));
            ok(cudnnCreate(&mut dnn));
            ok(cudnnSetStream(dnn, s));
        }
        let mut g = Self {
            stream: Rc::new(stream),
            dnn,
            conv_cache: RefCell::default(),
            blas,
            mods: Vec::new(),
            dispatch: Dispatch::default(),
            hardware: Hardware {
                gpu: unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned(),
                sm: major * 10 + minor,
                sm_count,
                cublas,
                driver,
                cudnn: unsafe { cudnnGetVersion() },
                jit: major > 8 || matches!(mode, Mode::CommonPtx),
            },
            funcs: HashMap::new(),
            weights: HashMap::new(),
            capture: RefCell::new(None),
            replay: RefCell::new(None),
        };
        let (nv, common): (&[u8], &[u8]) = if g.hardware.jit {
            (
                concat!(include_str!("../cuda/device/kernels.ptx"), "\0").as_bytes(),
                concat!(include_str!(concat!(env!("OUT_DIR"), "/common.ptx")), "\0").as_bytes(),
            )
        } else {
            (
                include_bytes!(concat!(env!("OUT_DIR"), "/nvvm80.cubin")),
                include_bytes!(concat!(env!("OUT_DIR"), "/common80.cubin")),
            )
        };
        for (blob, names) in [
            (nv, "rms_rust"),
            (
                common,
                "qkv bridge128 update noise point lnorm mean rope geglu attend act scvalue scstats scapply scmerge packed_gate attend_tile attend_wide time_input codec_norm sinc_table",
            ),
        ] {
            let m = g.module(blob).context("common CUDA module load failed")?;
            for name in names.split_whitespace() {
                g.symbol(m, name, 0)?;
            }
        }
        Ok(g)
    }

    pub(super) fn add_weight(&mut self, name: String, weight: Buf) {
        self.weights.insert(name, weight);
    }

    pub fn open(path: &Path, mode: Mode<'_>) -> Result<(Self, serde_json::Value)> {
        let file = std::fs::File::open(path)?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let pack = crate::prepare::checked_tensors(&map)?;
        let mut g = Self::context(mode)?;
        for (key, t) in pack.tensors {
            let buf = g.bytes(t.data().len())?;
            g.write(&buf, t.data());
            g.weights.insert(key.into(), buf);
        }
        g.dispatch = Dispatch::select(&mut g, mode);
        if g.dispatch.enabled() {
            // The 3x3 watermark kernels share a K-major [864, 192] layout.
            // Keep the original OIHW filters for very short inputs.
            for i in 0..3 {
                let key = format!("embed.main.{i}");
                let packed = g.bytes(864 * 192 * 4)?;
                let value = g.w(&format!("{key}.conv.weight"));
                let gate = g.w(&format!("{key}.gate.weight"));
                ensure!(value.bytes == 864 * 96 * 4 && gate.bytes == value.bytes);
                g.run(
                    "sc96_pack",
                    [864 * 192 / 256, 1, 1],
                    256,
                    0,
                    &[value.p, gate.p, packed.p],
                );
                g.weights.insert(format!("{key}.paired"), packed);
            }
            for i in 0..12 {
                g.pack(
                    &format!("blocks.{i}.attention"),
                    "qkvg",
                    &["wq", "wk", "wv", "gate"],
                )?;
                g.pack(&format!("blocks.{i}.mlp"), "up", &["w1", "w3"])?;
            }
        }
        Ok((g, pack.info))
    }
    fn pack(&mut self, prefix: &str, name: &str, parts: &[&str]) -> Result<()> {
        let keys: Vec<_> = parts
            .iter()
            .map(|s| format!("{prefix}.{s}.weight"))
            .collect();
        let width = self.w(&keys[0]).n();
        let all = self.bf(width * keys.len())?;
        for (i, key) in keys.into_iter().enumerate() {
            let region = all.at(i * width, width);
            self.copy(&region, self.w(&key));
            // The common path retains views, not a second copy of the weights.
            self.weights.insert(key, region);
        }
        self.weights.insert(format!("{prefix}.{name}"), all);
        Ok(())
    }
    pub(super) fn module(&mut self, blob: &[u8]) -> Result<Handle> {
        let mut m = 0;
        let rc = unsafe { cuModuleLoadData(&mut m, blob.as_ptr()) };
        ensure!(rc == 0, "cuModuleLoadData failed ({rc})");
        self.mods.push(m);
        Ok(m)
    }
    pub(super) fn symbol(&mut self, m: Handle, name: &str, sm: usize) -> Result<()> {
        let mut f = 0;
        let cname = CString::new(name)?;
        unsafe {
            ensure!(
                cuModuleGetFunction(&mut f, m, cname.as_ptr()) == 0,
                "kernel {name} unavailable"
            );
            if sm > 48 * 1024 {
                ensure!(
                    cuFuncSetAttribute(f, 8, sm as i32) == 0,
                    "insufficient shared memory for {name}"
                );
            }
        }
        self.funcs.insert(name.into(), f);
        Ok(())
    }
    #[cfg(feature = "sm86")]
    pub(super) fn silu_table(&self, m: Handle) -> Result<()> {
        let (mut addr, mut size) = (0, 0);
        unsafe {
            ensure!(
                cuModuleGetGlobal_v2(&mut addr, &mut size, m, c"silu_bf16".as_ptr()) == 0
                    && size == 131072,
                "invalid SiLU table"
            );
        }
        let raw: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let values = self.upload(&raw)?;
        let y = self.point(&values, &values, 2)?;
        unsafe {
            ok(cuMemcpyDtoDAsync_v2(addr, y.p, size, self.stream.handle));
        }
        self.sync();
        Ok(())
    }
    // Driver attributes 4..8: threshold, reserved current/high, used current/high.
    pub fn pool(&self) -> [u64; 5] {
        unsafe {
            let pool = self.stream.pool;
            let mut out = [0; 5];
            for (i, value) in out.iter_mut().enumerate() {
                ok(cuMemPoolGetAttribute(pool, 4 + i as i32, value));
            }
            out
        }
    }
    pub fn release_unused(&self) {
        self.sync();
        if self.stream.private_pool {
            unsafe {
                ok(cuMemPoolTrimTo(self.stream.pool, 0));
            }
        }
    }
    pub fn sync(&self) {
        unsafe {
            ok(cuStreamSynchronize(self.stream.handle));
        }
    }
    pub fn w(&self, k: &str) -> &Buf {
        self.weights
            .get(k)
            .unwrap_or_else(|| panic!("missing tensor {k}"))
    }
    pub fn bytes(&self, bytes: usize) -> Result<Buf> {
        assert!(bytes > 0 && bytes <= 1 << 30);
        if let Some(list) = self.replay.borrow_mut().as_mut() {
            let x = list.next().expect("scratch exhausted");
            assert_eq!(bytes, x.bytes);
            return Ok(x);
        }
        if let Some(rec) = self.capture.borrow_mut().as_mut()
            && let Some((index, value)) = rec
                .pool
                .iter()
                .enumerate()
                .find(|(_, v)| v.bytes == bytes && Rc::strong_count(&v._owner) == 1)
        {
            rec.order.push(index);
            return Ok(value.clone());
        }
        let b = self.allocate(bytes)?;
        if let Some(rec) = self.capture.borrow_mut().as_mut() {
            rec.order.push(rec.pool.len());
            rec.pool.push(b.clone());
        }
        Ok(b)
    }
    fn allocate(&self, bytes: usize) -> Result<Buf> {
        let mut p = 0;
        let status =
            unsafe { cuMemAllocFromPoolAsync(&mut p, bytes, self.stream.pool, self.stream.handle) };
        allocation_status(status, "buffer allocation", Some(bytes))?;
        Ok(Buf {
            p,
            bytes,
            _owner: Rc::new(Allocation(p, self.stream.clone())),
        })
    }
    /// A single optional allocation outside capture. On memory pressure
    /// keep using the smaller, per-shape allocations of the original path.
    pub fn try_workspace(&self, bytes: usize) -> Option<Buf> {
        self.allocate(bytes).ok()
    }
    pub fn bf(&self, n: usize) -> Result<Buf> {
        self.bytes(2 * n)
    }
    pub fn zero(&self, b: &Buf) {
        unsafe {
            ok(cuMemsetD8Async(b.p, 0, b.bytes, self.stream.handle));
        }
    }
    pub fn copy(&self, dest: &Buf, src: &Buf) {
        assert_eq!(dest.bytes, src.bytes);
        unsafe {
            ok(cuMemcpyDtoDAsync_v2(
                dest.p,
                src.p,
                src.bytes,
                self.stream.handle,
            ));
        }
    }
    pub fn write(&self, b: &Buf, data: &[u8]) {
        assert_eq!(b.bytes, data.len());
        unsafe {
            ok(cuMemcpyHtoDAsync_v2(
                b.p,
                data.as_ptr(),
                data.len(),
                self.stream.handle,
            ));
        }
        self.sync();
    }
    pub fn upload(&self, data: &[u8]) -> Result<Buf> {
        let b = self.bytes(data.len())?;
        self.write(&b, data);
        Ok(b)
    }
    pub fn floats(&self, x: &[f32]) -> Result<Buf> {
        self.upload(unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), size_of_val(x)) })
    }
    pub fn bf_in(&self, x: &[f32]) -> Result<Buf> {
        self.upload(
            &x.iter()
                .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
                .collect::<Vec<_>>(),
        )
    }
    pub fn read(&self, b: &Buf) -> Vec<u8> {
        let mut v = vec![0; b.bytes];
        unsafe {
            ok(cuMemcpyDtoHAsync_v2(
                v.as_mut_ptr(),
                b.p,
                b.bytes,
                self.stream.handle,
            ));
        }
        self.sync();
        v
    }
    pub fn bf_out(&self, b: &Buf) -> Vec<f32> {
        self.read(b)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&s| bf16::from_le_bytes(s).to_f32())
            .collect()
    }
    pub fn f_out(&self, b: &Buf) -> Vec<f32> {
        self.read(b)
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    }
    // Each scalar slot holds either a device pointer, a 32-bit integer or f32 bits (little endian).
    pub fn run(&self, name: &str, grid: [usize; 3], block: usize, sm: usize, args: &[u64]) {
        let mut ptrs: Vec<*mut c_void> = args
            .iter()
            .map(|x| std::ptr::from_ref(x).cast_mut().cast())
            .collect();
        unsafe {
            ok(cuLaunchKernel(
                self.funcs[name],
                grid[0] as _,
                grid[1] as _,
                grid[2] as _,
                block as _,
                1,
                1,
                sm as _,
                self.stream.handle,
                ptrs.as_mut_ptr(),
                std::ptr::null_mut(),
            ));
        }
    }
    pub fn map(&self, name: &str, n: usize, args: &[u64]) {
        let mut a = args.to_vec();
        a.push(n as u64);
        self.run(name, [n.div_ceil(256), 1, 1], 256, 0, &a);
    }
    pub fn point(&self, x: &Buf, y: &Buf, mode: u64) -> Result<Buf> {
        let z = self.bf(x.n())?;
        self.map("point", x.n(), &[x.p, y.p, z.p, y.n() as _, mode]);
        Ok(z)
    }
    pub fn norm(&self, x: &Buf, k: &str, width: usize, center: bool) -> Result<Buf> {
        let w = self.w(&format!("{k}.weight"));
        let z = self.bf(x.n())?;
        assert!(x.n().is_multiple_of(width));
        self.run(
            "lnorm",
            [x.n() / width, 1, 1],
            128,
            0,
            &[x.p, w.p, z.p, width as _, w.n() as _, center as _],
        );
        Ok(z)
    }
    pub fn linear(&self, x: &Buf, k: &str, rows: usize) -> Result<Buf> {
        self.project(x, k, rows, false)
    }
    pub(super) fn addmm(&self, x: &Buf, k: &str, rows: usize) -> Result<Buf> {
        self.project(x, k, rows, true)
    }
    fn project(&self, x: &Buf, k: &str, rows: usize, fuse: bool) -> Result<Buf> {
        let w = self.w(&format!("{k}.weight"));
        assert!(x.n().is_multiple_of(rows));
        let d = x.n() / rows;
        assert!(w.n().is_multiple_of(d));
        let cols = w.n() / d;
        let z = self.bf(rows * cols)?;
        let bias = self.weights.get(&format!("{k}.bias"));
        let beta = if fuse {
            let b = bias.expect("missing projection bias");
            for r in 0..rows {
                self.copy(&z.at(r * cols, cols), b);
            }
            1.
        } else {
            0.
        };
        unsafe {
            ok(cublasGemmEx(
                self.blas, 1, 0, cols as _, rows as _, d as _, &1., w.p, 14, d as _, x.p, 14,
                d as _, &beta, z.p, 14, cols as _, 68, -1,
            ));
        }
        if fuse {
            return Ok(z);
        }
        match bias {
            Some(b) => {
                assert_eq!(b.n(), cols);
                self.point(&z, b, 0)
            }
            None => Ok(z),
        }
    }
    pub fn rf_attention(&self, frames: usize, keys: usize) -> Option<&'static str> {
        // Both phases are validated as a pair when the table is loaded.
        self.dispatch.route(1, frames)?;
        match keys {
            ..=256 => Some("attend_tile"),
            257..=512 => Some("attend_wide"),
            _ => None,
        }
    }
    #[allow(clippy::too_many_arguments)] // Mirrors the CUDA tensor layout and masking parameters.
    pub fn attn(
        &self,
        q: &Buf,
        k: &Buf,
        v: &Buf,
        mask: Option<&Buf>,
        n: usize,
        len: usize,
        dim: usize,
        vpitch: usize,
        local: bool,
    ) -> Result<Buf> {
        let z = self.bf(q.n())?;
        let batch = q.n() / (dim * n);
        assert!(
            q.n() == batch * dim * n
                && k.n() >= batch * len * dim
                && v.n() >= (batch * len - 1) * vpitch + dim
        );
        const TM: usize = 12;
        if dim == 1280
            && vpitch == 1280
            && !local
            && let Some(bias) = mask
            && let Some(kernel) = self.rf_attention(n, len)
        {
            self.run(
                kernel,
                [n.div_ceil(TM), 20, batch],
                128,
                TM * len.next_multiple_of(32) * 4,
                &[q.p, k.p, v.p, bias.p, z.p, n as _, len as _],
            );
            return Ok(z);
        }
        self.run(
            "attend",
            [q.n() / 64, 1, 1],
            128,
            len * 4,
            &[
                q.p,
                k.p,
                v.p,
                mask.map_or(0, |b| b.p),
                z.p,
                n as _,
                len as _,
                dim as _,
                vpitch as _,
                local as _,
                mask.is_some() as _,
            ],
        );
        Ok(z)
    }
    pub fn graph(&self, scratch: Option<&Buf>, build: impl Fn() -> Result<()>) -> Result<Graph> {
        self.sync();
        assert!(self.capture.replace(Some(Recording::default())).is_none());
        let warm = build();
        let Recording { mut pool, order } = self.capture.take().unwrap();
        warm?;
        self.sync();
        // Validate the entire layout before replacing a single slot. A miss
        // keeps the warm-up allocations and their original aliasing intact.
        let shared = if let Some(buf) = scratch
            && let Some(offsets) = scratch_offsets(pool.iter().map(|b| b.bytes), buf.bytes)
        {
            for (slot, offset) in pool.iter_mut().zip(offsets) {
                *slot = buf.at(offset / 2, slot.n());
            }
            true
        } else {
            false
        };
        let replay: Vec<_> = order.into_iter().map(|i| pool[i].clone()).collect();
        self.replay.replace(Some(replay.into_iter()));
        let (mut raw, mut exec) = (0, 0);
        unsafe {
            let begin = cuStreamBeginCapture_v2(self.stream.handle, 1);
            if begin != 0 {
                self.replay.take();
                allocation_status(begin, "graph capture", None)?;
            }
            // The replay uses only recorded slots. Always end capture before
            // propagating an error or dropping any of the referenced buffers.
            let result = build();
            let end = cuStreamEndCapture(self.stream.handle, &mut raw);
            let remaining = self.replay.take().unwrap().len();
            allocation_status(end, "graph capture", None)?;
            let status = result.and_then(|()| {
                assert_eq!(remaining, 0);
                allocation_status(
                    cuGraphInstantiateWithFlags(&mut exec, raw, 0),
                    "graph instantiation",
                    None,
                )
            });
            ok(cuGraphDestroy(raw));
            status?;
        }
        Ok(Graph {
            stream: self.stream.clone(),
            exec,
            shared,
            _scratch: pool,
        })
    }
}
// Buf::at addresses BF16 elements. Preserve the alignment of CUDA
// allocations even when the previous slot ended on a smaller boundary.
fn scratch_offsets(sizes: impl Iterator<Item = usize>, capacity: usize) -> Option<Vec<usize>> {
    let mut end = 0usize;
    sizes
        .map(|size| {
            let start = end.checked_next_multiple_of(256)?;
            end = start.checked_add(size)?;
            (size != 0 && size % 2 == 0 && end <= capacity).then_some(start)
        })
        .collect()
}
// During the warm step only the pool owns a dead allocation. Record its
// index for each allocation site so capture sees the exact same aliasing.
// Consecutive uses are ordered on one stream, including cuBLAS calls.
#[derive(Default)]
struct Recording {
    pool: Vec<Buf>,
    order: Vec<usize>,
}
pub struct Graph {
    stream: Rc<Stream>,
    exec: u64,
    pub shared: bool,
    _scratch: Vec<Buf>,
}
impl Graph {
    pub fn private_bytes(&self) -> usize {
        if self.shared {
            0
        } else {
            self._scratch.iter().map(|b| b.bytes).sum()
        }
    }
    pub fn launch(&self) -> Result<()> {
        unsafe {
            allocation_status(
                cuGraphLaunch(self.exec, self.stream.handle),
                "graph launch",
                None,
            )
        }
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            cuStreamSynchronize(self.stream.handle);
            cuGraphExecDestroy(self.exec);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synchronous_oom_keeps_the_requested_size() {
        let e = allocation_status(CUDA_ERROR_OUT_OF_MEMORY, "buffer allocation", Some(8192))
            .unwrap_err();
        let oom = e.downcast_ref::<OutOfMemory>().unwrap();
        assert_eq!(oom.bytes, Some(8192));
        assert_eq!(oom.operation, "buffer allocation");
        assert!(allocation_status(0, "buffer allocation", Some(8192)).is_ok());
    }

    #[test]
    #[ignore = "requires a CUDA device with stream-ordered memory pools"]
    fn retention_is_local_to_each_stream() {
        fn threshold(stream: &Stream) -> u64 {
            let mut v = 0;
            unsafe { ok(cuMemPoolGetAttribute(stream.pool, 4, &mut v)) };
            v
        }
        unsafe { ok(cuInit(0)) };
        let shared = Stream::new(0).unwrap();
        let before = threshold(&shared);
        let a = Stream::new(3072 << 20).unwrap();
        let b = Stream::new(512 << 20).unwrap();
        assert_ne!(shared.pool, a.pool);
        assert_ne!(a.pool, b.pool);
        assert_eq!(threshold(&a), 3072 << 20);
        assert_eq!(threshold(&b), 512 << 20);
        assert_eq!(threshold(&shared), before);
        drop(a);
        assert_eq!(threshold(&b), 512 << 20);
        drop(b);
        assert_eq!(threshold(&shared), before);
    }
    #[test]
    fn pool_setting_is_opt_in_and_checked() {
        assert_eq!(retention(None).unwrap(), 0);
        assert_eq!(retention(Some("0")).unwrap(), 0);
        assert_eq!(retention(Some("3072")).unwrap(), 3072_u64 << 20);
        for v in ["-1", "bad", "17592186044416"] {
            assert!(retention(Some(v)).is_err());
        }
    }
    #[test]
    fn layout_includes_alignment_and_allows_exact_fit() {
        let layout = |cap| scratch_offsets([2, 256, 258, 4].into_iter(), cap);
        assert_eq!(layout(1028), Some(vec![0, 256, 512, 1024]));
        assert_eq!(layout(1027), None);
    }
    #[test]
    fn invalid_layout_falls_back_before_capture() {
        for sizes in [[6, 1], [2, 0], [usize::MAX - 1, 2], [2, usize::MAX - 1]] {
            assert_eq!(scratch_offsets(sizes.into_iter(), usize::MAX), None);
        }
    }
}
