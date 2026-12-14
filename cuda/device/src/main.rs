mod q;
// Compiled by cuda-oxide through libNVVM and nvJitLink for both RF phases.
use cuda_device::{SharedArray, convert, cuda_module, float, kernel, thread, warp};
#[cuda_module]
mod kernels {
    use super::*;
    // SAFETY: one CTA per row, exactly 128 threads, contiguous non-overlapping
    // bf16 buffers. w is [1280] for final RMS, [2,b,1280] for modulation.
    #[kernel]
    pub unsafe fn rms_rust(
        x: *const u16,
        w: *const u16,
        y: *mut u16,
        n: u32,
        b: u32,
        eps: f32,
        last: u32,
    ) {
        static mut TMP: SharedArray<f32, 129> = SharedArray::UNINIT;
        let lane = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize;
        let base = row * 1280 + lane;
        let mut val = [0.0f32; 10];
        let mut sum = 0.0f32;
        unsafe {
            let s = core::ptr::addr_of_mut!(TMP) as *mut f32;
            let mut j = 0;
            while j < 10 {
                let v = convert::bf16_to_f32(*x.add(base + j * 128));
                val[j] = v;
                sum += v * v;
                j += 1;
            }
            *s.add(lane) = sum;
            thread::sync_threads();
            if lane < 32 {
                let q = s.add(lane * 4);
                let mut t = *q + *q.add(1) + *q.add(2) + *q.add(3);
                t += warp::shuffle_down_f32(t, 16);
                t += warp::shuffle_down_f32(t, 8);
                t += warp::shuffle_down_f32(t, 4);
                t += warp::shuffle_down_f32(t, 2);
                t += warp::shuffle_down_f32(t, 1);
                if lane == 0 {
                    *s.add(128) = float::rsqrt_approx_f32(t * (1.0 / 1280.0) + eps);
                }
            }
            thread::sync_threads();
            let inv = *s.add(128);
            // Keep the CTA-uniform final-vs-modulated branch outside the stores.
            if last != 0 {
                let mut j = 0;
                while j < 10 {
                    let i = lane + j * 128;
                    let o = val[j] * inv * convert::bf16_to_f32(*w.add(i));
                    *y.add(base + j * 128) = convert::cvt_bf16x2_f32(o, 0.0) as u16;
                    j += 1;
                }
            } else {
                let shift = (row as u32 / n * 1280) as usize;
                let mut j = 0;
                while j < 10 {
                    let i = lane + j * 128;
                    let o =
                        val[j] * inv * convert::bf16_to_f32(*w.add(b as usize * 1280 + shift + i))
                            + convert::bf16_to_f32(*w.add(shift + i));
                    *y.add(base + j * 128) = convert::cvt_bf16x2_f32(o, 0.0) as u16;
                    j += 1;
                }
            }
        }
    }
}
fn main() {}
