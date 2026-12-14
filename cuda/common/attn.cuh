// 12 queries share K/V. One 128-thread CTA per RF head and query tile.
// Keep the short path and specialize the extended 257..512-key path.
constexpr int TM=12;
static_assert(TM % 4 == 0);
template<int GROUPS>
__device__ __forceinline__ void tile_body(const BF *__restrict__ q, const BF *__restrict__ k,
                 const BF *__restrict__ v, const BF *__restrict__ mask,
                 BF *__restrict__ out, int n, int len) {
    int i=threadIdx.x, lane=i%32, warp=i/32;
    int base=blockIdx.x*TM, b=blockIdx.z, offset=blockIdx.y*64;
    int first=(b*n+base)*1280+offset;
    int kv=b*len*1280+offset;
    const unsigned all=0xffffffffu;
    __shared__ __align__(16) unsigned qtile[TM][32];
    __shared__ float den[TM];
    extern __shared__ float tile_scores[];
    // Key padding here is internal, never increases the audio length.
    int stride=(len+31)&~31;
    #pragma unroll
    for(int a=0;a<TM;a+=4){
        int row=a+warp;
        qtile[row][lane]= base+row<n ?
              reinterpret_cast<const unsigned*>(q+first+row*1280)[lane] : 0u;
    }
    __syncthreads();
    // One key per lane, independent accumulators across queries.
    for(int t=i;t<stride;t+=128){
        float acc[TM]={};
        bool valid=t<len && mask[b*len+t]==0;
        if(valid){
            #pragma unroll 1
            for(int j=0;j<8;j++){
                uint4 words=reinterpret_cast<const uint4*>(k+kv+t*1280)[j];
                unsigned bits[]={words.x,words.y,words.z,words.w};
                #pragma unroll
                for(int u=0;u<4;u++){
                    float lo=fp(BF(bits[u])),hi=fp(BF(bits[u]>>16));
                    #pragma unroll
                    for(int a=0;a<TM;a++){
                        unsigned x=qtile[a][j*4+u];
                        acc[a]=__fmaf_rn(fp(BF(x)),lo,acc[a]);
                        acc[a]=__fmaf_rn(fp(BF(x>>16)),hi,acc[a]);
                    }
                }
            }
        }
        #pragma unroll
        for(int a=0;a<TM;a++) tile_scores[a*stride+t]=valid?acc[a]*0.125f:-1.e30f;
    }
    __syncthreads();
    // Use the same groups (lane + 128, then +64, then +32) before
    // reducing within the warp. The masked sentinel has exp == 0.
    #pragma unroll
    for(int row=warp;row<TM;row+=4){
        float *s=tile_scores+row*stride;
        float x[GROUPS*4],best=-1.e30f;
        #pragma unroll
        for(int j=0;j<GROUPS*4;j++){
            int t=lane+j*32;
            x[j]=t<stride?s[t]:-1.e30f;
            best=fmaxf(best,x[j]);
        }
        #pragma unroll
        for(int d=16;d;d/=2)best=fmaxf(best,__shfl_xor_sync(all,best,d));
        #pragma unroll
        for(int j=0;j<GROUPS*4;j++){
            int t=lane+j*32;
            if(t<stride){ x[j]=expf(x[j]-best);s[t]=x[j]; }
            else x[j]=0.f;
        }
        // Each original lane first summed its keys in increasing order
        // at distance 128. Only then reduce lanes in halves.
        #pragma unroll
        for(int k=1;k<GROUPS;++k) {
            #pragma unroll
            for(int col=0;col<4;++col)x[col]+=x[4*k+col];
        }
        float z=(x[0]+x[2])+(x[1]+x[3]);
        #pragma unroll
        for(int d=16;d;d/=2)z+=__shfl_xor_sync(all,z,d);
        if(!lane)den[row]=z;
    }
    __syncthreads();
    // Two rows per pair of warps at each iteration. All 64 value
    // components are contiguous. Advance through time in original order.
    int r=i/64,col=i%64;
    float sums[TM/2]={};
    #pragma unroll 4
    for(int t=0;t<len;t++){
        float val=fp(v[kv+t*1280+col]);
        #pragma unroll
        for(int a=0;a<TM/2;a++)
            sums[a]=__fmaf_rn(tile_scores[(r+2*a)*stride+t],val,sums[a]);
    }
    #pragma unroll
    for(int a=0;a<TM/2;a++){
        int row=r+a*2;
        if(base+row<n) out[first+row*1280+col]=bf(sums[a]/den[row]);
    }
}

extern "C" __global__ __launch_bounds__(128)
void attend_tile(const BF *q,const BF *k,const BF *v,const BF *mask,BF *out,int n,int len) {
    tile_body<2>(q,k,v,mask,out,n,len);
}

extern "C" __global__ __launch_bounds__(128)
void attend_wide(const BF *q,const BF *k,const BF *v,const BF *mask,BF *out,int n,int len) {
    tile_body<4>(q,k,v,mask,out,n,len);
}
