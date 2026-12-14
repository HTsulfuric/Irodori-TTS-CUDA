// Regenerate compute_80 PTX from cargo-oxide's NVVM IR. See docs/DEVELOPMENT.md.
use std::{ffi::c_char, fs, ptr};

type Program = *mut std::ffi::c_void;
unsafe extern "C" {
    fn nvvmCreateProgram(p: *mut Program) -> i32;
    fn nvvmDestroyProgram(p: *mut Program) -> i32;
    fn nvvmAddModuleToProgram(p: Program, data: *const u8, len: usize, name: *const c_char) -> i32;
    fn nvvmCompileProgram(p: Program, count: i32, options: *const *const c_char) -> i32;
    fn nvvmGetCompiledResultSize(p: Program, n: *mut usize) -> i32;
    fn nvvmGetCompiledResult(p: Program, data: *mut u8) -> i32;
    fn nvvmGetProgramLogSize(p: Program, n: *mut usize) -> i32;
    fn nvvmGetProgramLog(p: Program, data: *mut u8) -> i32;
}
struct Compiler(Program);
impl Drop for Compiler {
    fn drop(&mut self) {
        unsafe {
            nvvmDestroyProgram(&mut self.0);
        }
    }
}
impl Compiler {
    fn check(&self, status: i32) -> Result<(), String> {
        if status == 0 {
            return Ok(());
        }
        let mut n = 0;
        unsafe {
            if nvvmGetProgramLogSize(self.0, &mut n) == 0 && n > 0 {
                let mut log = vec![0; n];
                if nvvmGetProgramLog(self.0, log.as_mut_ptr()) == 0 {
                    return Err(format!("NVVM {status}: {}", String::from_utf8_lossy(&log)));
                }
            }
        }
        Err(format!("NVVM error {status}"))
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ir = fs::read("cuda/device/irodori_device.ll")?;
    let options = [c"-arch=compute_80".as_ptr(), c"-fma=0".as_ptr()];
    let mut p = ptr::null_mut();
    let mut ptx = unsafe {
        if nvvmCreateProgram(&mut p) != 0 {
            return Err("nvvmCreateProgram failed".into());
        }
        let compiler = Compiler(p);
        compiler.check(nvvmAddModuleToProgram(
            p,
            ir.as_ptr(),
            ir.len(),
            c"rf".as_ptr(),
        ))?;
        compiler.check(nvvmCompileProgram(
            p,
            options.len() as i32,
            options.as_ptr(),
        ))?;
        let mut n = 0;
        compiler.check(nvvmGetCompiledResultSize(p, &mut n))?;
        let mut data = vec![0; n];
        compiler.check(nvvmGetCompiledResult(p, data.as_mut_ptr()))?;
        String::from_utf8(data)?
    };
    if ![".target sm_80", ".entry rms_rust", ".entry q_rust"]
        .iter()
        .all(|s| ptx.contains(s))
    {
        return Err("unexpected target or missing kernel".into());
    }
    if ptx.ends_with('\0') {
        ptx.pop();
    }
    fs::write("cuda/device/kernels.ptx", ptx)?;
    Ok(())
}
