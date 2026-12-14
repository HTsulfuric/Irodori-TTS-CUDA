// Fused residual, RMS and timestep modulation, one block per audio frame.
// Preserve the 32-lane x 4 accumulators used for contiguous FP32 means on SM86.
using BF=unsigned short;
__device__ __forceinline__ float fp(BF x) {return __uint_as_float(unsigned(x)<<16);}
__device__ __forceinline__ BF bf(float x) {
    BF y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
template<int T>
__device__ __forceinline__ void body(const BF* __restrict__ x, const BF* __restrict__ gate,
        const BF* __restrict__ y, const BF* __restrict__ shift, const BF* __restrict__ scale,
        BF* __restrict__ out, BF* __restrict__ h, int frames, float eps) {
    const int lane=threadIdx.x, base=blockIdx.x*1280, mod=(blockIdx.x/frames)*1280;
    constexpr int L=1280/T;
    __shared__ float square[T==128?1:1280];
    __shared__ float accum[128];
    __shared__ float inv;
    float z[L],s[L],a[L];
    float v=0;
    #pragma unroll
    for (int i=0;i<L;i++){
        const int j=lane+i*T;
        s[i]=fp(scale[mod+j]);
        a[i]=fp(shift[mod+j]);
        BF val=bf(fp(x[base+j])+fp(bf(fp(gate[mod+j])*fp(y[base+j]))));
        out[base+j]=val;
        z[i]=fp(val);
        float q=z[i]*z[i];
        if constexpr (T==128) v+=q;
        else square[j]=q;
    }
    if constexpr (T!=128){
        __syncthreads();
        if (lane<128){
            #pragma unroll
            for(int i=0;i<10;i++) v+=square[lane+i*128];
        }
    }
    if(lane<128) accum[lane]=v;
    __syncthreads();
    if(lane<32) {
        int j=lane*4;
        float total=((accum[j]+accum[j+1])+accum[j+2])+accum[j+3];
        #pragma unroll
        for (int delta=16;delta;delta>>=1) total+=__shfl_down_sync(0xffffffffU,total,delta);
        if (!lane) inv=rsqrtf(total*(1.0f/1280.0f)+eps);
    }
    __syncthreads();
    float r=inv;
    #pragma unroll
    for(int i=0;i<L;i++) h[base+lane+i*T]=bf((z[i]*r)*s[i]+a[i]);
}

#define KERNEL(T) extern "C" __global__ void bridge##T(const BF* x,const BF* g,const BF* y,const BF* sh,const BF* sc,BF* out,BF* h,int f,float eps){body<T>(x,g,y,sh,sc,out,h,f,eps);}
KERNEL(128)
