// SM86, RF first half, 48 frames. [144,1280] @ [5120,1280]^T.
// One 48x64 output tile per CTA. Two warps and two shared stages.
use cuda_device::{
    DynamicSharedArray, async_copy::*, convert::cvt_bf16x2_f32, cuda_module, kernel, launch_bounds,
    ptx_asm, shared::cvta_generic_to_shared_u32, thread, wmma::*,
};

#[cuda_module]
mod projection {
    use super::*;
    // SAFETY: 3x80 CTAs of 64 threads, 14336 B dynamic shared memory,
    // contiguous, non-overlapping matrices with 16-byte aligned device bases.
    #[kernel]
    #[launch_bounds(64)]
    pub unsafe fn q_rust(x: *const u32, w: *const u32, out: *mut u32, rows: u32) {
        if rows != 144 {
            return;
        }
        let m = thread::blockIdx_x() as usize * 48;
        let n = thread::blockIdx_y() as usize * 64;
        let t = thread::threadIdx_x() as usize;
        let lane = t % 32;
        let wn = (t / 32) * 32;
        let s = DynamicSharedArray::<u32>::get();
        let mut acc = [[[0.0f32; 4]; 4]; 3];
        // Index in units of 16 bytes. XOR the low two row bits into the column.
        macro_rules! swz {
            ($a:expr) => {
                ((($a) ^ ((($a) >> 3) & 3)) * 4)
            };
        }
        let a = swz!((lane % 16) * 4 + lane / 16);
        let b = swz!((wn + lane % 16) * 4 + lane / 16);
        macro_rules! load {
            ($dst:expr,$off:expr) => {{
                let dst = $dst;
                let k = $off * 16 + (t%4)*4;
                let j = t/4;
                macro_rules! copy {
                    ($src:ident,$base:ident,$y:literal,$row:literal) => {
                        let d = cvta_generic_to_shared_u32(dst.add($y*16+swz!(t+$row*4)) as *const u8);
                        let g = $src.add(($base+j+$row)*640+k) as u64;
                        ptx_asm!("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;",
                                 in("r") d, in("l") g, clobber("memory"));
                    };
                }
                copy!(x,m,0,0); copy!(x,m,0,16); copy!(x,m,0,32);
                copy!(w,n,48,0); copy!(w,n,48,16); copy!(w,n,48,32); copy!(w,n,48,48);
            }};
        }
        macro_rules! half_step {
            ($src:expr,$h:literal) => {{
                let ap = $src.add(a ^ ($h * 8));
                let bp = $src.add(48 * 16 + (b ^ ($h * 8)));
                let a0 = ldmatrix_x4(ap);
                let a1 = ldmatrix_x4(ap.add(256));
                let a2 = ldmatrix_x4(ap.add(512));
                let b0 = ldmatrix_x4(bp);
                let b1 = ldmatrix_x4(bp.add(256));
                macro_rules! update {
                    ($i:literal, $va:ident) => {{
                        acc[$i][0] = mma_m16n8k16_f32_bf16(acc[$i][0], $va, [b0[0], b0[2]]);
                        acc[$i][1] = mma_m16n8k16_f32_bf16(acc[$i][1], $va, [b0[1], b0[3]]);
                        acc[$i][2] = mma_m16n8k16_f32_bf16(acc[$i][2], $va, [b1[0], b1[2]]);
                        acc[$i][3] = mma_m16n8k16_f32_bf16(acc[$i][3], $va, [b1[1], b1[3]]);
                    }};
                }
                update!(0, a0);
                update!(1, a1);
                update!(2, a2);
            }};
        }
        unsafe {
            load!(s, 0);
            cp_async_commit_group();
            let mut k = 0usize;
            // Match policy 5's eight-way K-loop unroll. Constant stage parity
            // leaves shared offsets statically known and avoids a per-tile branch.
            macro_rules! step {
                ($u:literal) => {{
                    cp_async_wait_group(0);
                    thread::sync_threads();
                    if k + $u + 1 < 40 {
                        load!(s.add((($u + 1) % 2) * 1792), k + $u + 1);
                    }
                    cp_async_commit_group();
                    let src = s.add(($u % 2) * 1792);
                    half_step!(src, 0);
                    half_step!(src, 1);
                }};
            }
            while k < 40 {
                step!(0);
                step!(1);
                step!(2);
                step!(3);
                step!(4);
                step!(5);
                step!(6);
                step!(7);
                k += 8;
            }
            macro_rules! store {
                ($i:literal,$j:literal) => {{
                    let dst =
                        out.add((m + $i * 16 + lane / 4) * 2560 + (n + wn + $j * 8) / 2 + lane % 4);
                    let v = acc[$i][$j];
                    *dst = cvt_bf16x2_f32(v[0], v[1]);
                    *dst.add(8 * 2560) = cvt_bf16x2_f32(v[2], v[3]);
                }};
            }
            store!(0, 0);
            store!(0, 1);
            store!(0, 2);
            store!(0, 3);
            store!(1, 0);
            store!(1, 1);
            store!(1, 2);
            store!(1, 3);
            store!(2, 0);
            store!(2, 1);
            store!(2, 2);
            store!(2, 3);
        }
    }
}
