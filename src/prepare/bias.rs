//! The three-row AdaLN up-projection fuses the bias before BF16 rounding.
//! Keep this small cuBLASLt operation isolated from the inference hot path.
use crate::gpu::{Buf, Gpu};

#[link(name = "cublasLt")]
unsafe extern "C" {
    fn cublasLtGetVersion() -> usize;
    fn cublasLtCreate(h: *mut u64) -> i32;
    fn cublasLtDestroy(h: u64) -> i32;
    fn cublasLtMatmulDescCreate(h: *mut u64, compute: i32, scale: i32) -> i32;
    fn cublasLtMatmulDescDestroy(h: u64) -> i32;
    fn cublasLtMatmulDescSetAttribute(
        h: u64,
        attr: i32,
        ptr: *const std::ffi::c_void,
        len: usize,
    ) -> i32;
    fn cublasLtMatrixLayoutCreate(h: *mut u64, dtype: i32, m: u64, n: u64, ld: i64) -> i32;
    fn cublasLtMatrixLayoutDestroy(h: u64) -> i32;
    fn cublasLtMatmul(
        h: u64,
        op: u64,
        alpha: *const f32,
        a: u64,
        ad: u64,
        b: u64,
        bd: u64,
        beta: *const f32,
        c: u64,
        cd: u64,
        d: u64,
        dd: u64,
        algo: u64,
        workspace: u64,
        bytes: usize,
        stream: u64,
    ) -> i32;
}

struct Handle(u64, unsafe extern "C" fn(u64) -> i32);
impl Drop for Handle {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe {
                (self.1)(self.0);
            }
        }
    }
}
impl Handle {
    fn set<T>(&self, attr: i32, x: &T) -> Option<()> {
        let status = unsafe {
            cublasLtMatmulDescSetAttribute(
                self.0,
                attr,
                std::ptr::from_ref(x).cast(),
                size_of::<T>(),
            )
        };
        (status == 0).then_some(())
    }
    fn matrix(m: u64, n: u64) -> Option<Self> {
        let mut d = Self(0, cublasLtMatrixLayoutDestroy);
        (unsafe { cublasLtMatrixLayoutCreate(&mut d.0, 14, m, n, m as i64) } == 0).then_some(d)
    }
}
pub(super) struct Bias {
    lt: Handle,
    op: Handle,
    w: Handle,
    x: Handle,
    y: Handle,
    scratch: Buf,
}
impl Bias {
    pub fn version() -> usize {
        unsafe { cublasLtGetVersion() }
    }
    pub fn new(g: &Gpu) -> Option<Self> {
        let mut lt = Handle(0, cublasLtDestroy);
        let mut op = Handle(0, cublasLtMatmulDescDestroy);
        unsafe {
            if cublasLtCreate(&mut lt.0) != 0 || cublasLtMatmulDescCreate(&mut op.0, 68, 0) != 0 {
                return None;
            }
        }
        op.set(3, &1i32)?; // transpose A
        op.set(7, &4i32)?; // BIAS epilogue
        Some(Self {
            lt,
            op,
            w: Handle::matrix(192, 1280)?,
            x: Handle::matrix(192, 3)?,
            y: Handle::matrix(1280, 3)?,
            scratch: g.try_workspace(1 << 20)?,
        })
    }
    pub fn run(&self, g: &Gpu, x: &Buf, k: &str) -> Option<Buf> {
        let w = g.w(&format!("{k}.weight"));
        let b = g.w(&format!("{k}.bias"));
        assert_eq!((x.n(), w.n(), b.n()), (3 * 192, 1280 * 192, 1280));
        let y = g.try_workspace(2 * 3 * 1280)?;
        self.op.set(8, &b.p)?;
        let status = unsafe {
            cublasLtMatmul(
                self.lt.0,
                self.op.0,
                &1.,
                w.p,
                self.w.0,
                x.p,
                self.x.0,
                &0.,
                y.p,
                self.y.0,
                y.p,
                self.y.0,
                0,
                self.scratch.p,
                self.scratch.bytes,
                g.stream.handle,
            )
        };
        (status == 0).then_some(y)
    }
}
