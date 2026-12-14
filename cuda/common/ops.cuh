// Shared RF helpers. Compiled with bridge.cuh and --fmad=false.
// Round intermediate values to BF16 at the same points as the PyTorch graph.

// One warp per head. Q,K use the same order of the 64-term mean reduction;
// V takes the third plane to avoid a separate strided tensor copy.
extern "C" __global__ void qkv(const BF* q,const BF* k,const BF* v,
        const BF* wq,const BF* wk,const float* cos,const float* sin,
        BF* qo,BF* ko,BF* vo,int frames,int pitch,int length,float eps) {
    int row=blockIdx.x*4+threadIdx.x/32, col=threadIdx.x%32, b=blockIdx.y;
    int h=row%20, f=row/20, idx=(b*frames+f)*pitch+h*64+col;
    int dst=(b*(blockIdx.z?length:frames)+f)*1280+h*64+col;
    if (blockIdx.z==2) {
        vo[dst]=v[idx]; vo[dst+32]=v[idx+32]; return;
    }
    const BF *src=blockIdx.z?k:q, *weight=blockIdx.z?wk:wq;
    BF *out=blockIdx.z?ko:qo;
    float a=fp(src[idx]), c=fp(src[idx+32]), sum=a*a+c*c;
    #pragma unroll
    for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d);
    float inv=rsqrtf(sum*(1.f/64.f)+eps);
    #pragma unroll
    for(int j=0;j<2;++j) {
        float x=fp(bf(((j?c:a)*inv)*fp(weight[h*64+col+32*j])));
        if (h<10) {
            float other=__shfl_xor_sync(0xffffffffu,x,1);
            int pos=f*32+col/2+j*16;
            x=(col&1)?(other*sin[pos]+x*cos[pos]):(x*cos[pos]-other*sin[pos]);
        }
        out[dst+j*32]=bf(x);
    }
}


// CFG before the midpoint, unguided afterwards. The time scalar is device FP32.
extern "C" __global__ void update(BF* x,const BF* v,const float* dt,int num,int b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=num)return;
    float full=fp(v[i]), velocity=full;
    if (b==3) {
        float a=fp(bf(3.f*fp(bf(full-fp(v[i+num])))));
        float s=fp(bf(5.f*fp(bf(full-fp(v[i+2*num])))));
        velocity=fp(bf(fp(bf(full+a))+s));
    }
    x[i]=bf(fp(x[i])+fp(bf(velocity*fp(bf(dt[0])))));
}
