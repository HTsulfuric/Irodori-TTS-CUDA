// SM86 BF16 row-major RF projections. Each warp owns its output for the entire reduction.
// N, K, tile, pipeline depth and reduction order are compile-time constants.
using U = unsigned;
using V = uint4;


__device__ __forceinline__ U pack(float lo,float hi) {
    U r;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}
__device__ __forceinline__ U add_pair(U v,float lo,float hi) {
    return pack(__fadd_rn(__uint_as_float(v<<16),lo),__fadd_rn(__uint_as_float(v & 0xffff0000u),hi));
}
__device__ __forceinline__ V ld4(U addr) {
    V v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(addr):"memory");
    return v;
}
__device__ __forceinline__ void dot(float *v,V a,U b0,U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ U swizzle(U idx) {
    // Four 16-byte vectors per row. XOR makes each 8-row LDSM bank-disjoint.
    return idx ^ ((idx >> 3)&3);
}
template<int R,int T,int K,bool FULL>
__device__ __forceinline__ void copy_tile(U s,const V *src,int start,int limit,int k) {
    #pragma unroll
    for(int i=0;i<R*4;i+=T) {
        int idx=i+threadIdx.x;
        int row=start+(idx>>2);
        if((R*4%T==0 || idx<R*4)) {
            const V *g=src+((FULL || row<limit)?row:0)*(K/8)+(idx&3)+k*4;
            U addr=s+swizzle(idx)*16;
            if constexpr(FULL) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr),"l"(g):"memory");
            } else {
                int len=(row<limit)?16:0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(addr),"l"(g),"r"(len):"memory");
            }
        }
    }
}
// ORDER 0: contiguous, 1: tail 32 first, 2: alternating 32-wide sums,
// 3: tail first then alternating sums, 4: two halves with intermediate BF16,
// 5: two halves with FP32, 6: chunks of 448 with BF16 carried forward.
// 7,9: independent BF16 partial sums (448/416), 8: FP32 partials (448).
template<int BM,int BN,int WM,int WN,int S,int K,int N,int ORDER>
struct Dense {
    static constexpr int T=(BM/WM)*(BN/WN)*32, STAGE=(BM+BN)*64;
    static constexpr int I=WM/16,J=WN/16;
    static constexpr bool DUAL=ORDER==2||ORDER==3;
    static constexpr int L=K/32+(ORDER==3), GROUP=ORDER==9?13:(ORDER>=6?14:(ORDER==4||ORDER==5?20:L));
    static constexpr bool INDEPENDENT=ORDER==7||ORDER==9, FP=ORDER==5||ORDER==8;
    static_assert(K%32==0 && N%16==0 && BM%WM==0 && BN%WN==0 && WM%16==0 && WN%16==0);
    static_assert(T<=1024 && S>=2 && S<=8 && GROUP>=S);
    static_assert((ORDER!=1 && ORDER!=3) || K==3680);

    __device__ __forceinline__ static void load(U buf,const V* x,const V* w,int m,int n,int it,int rows) {
        U s=buf+(it%S)*STAGE;
        int k=it;
        if constexpr(ORDER==1) k=it?it-1:K/32-1;
        if constexpr(ORDER==3) {
            // A virtual zero half-tile gives the 32-wide tail its original accumulator.
            k=it>1?it-2:K/32-1;
            if(it==1) rows=0;
        }
        copy_tile<BM,T,K,false>(s,x,m,rows,k);
        copy_tile<BN,T,K,N%BN==0>(s+BM*64,w,n,N,k);
    }

    struct Frag { float v[I][J][8]; };
    __device__ __forceinline__ static void update(Frag& acc,U a0,U ar,U br) {
        U b0=a0+BM*64;
        #pragma unroll
        for(int h=0;h<2;++h){
            V a[I],b[J];
            #pragma unroll
            for(int i=0;i<I;i++) a[i]=ld4(a0+i*1024+(ar^(h*32)));
            #pragma unroll
            for(int j=0;j<J;j++) b[j]=ld4(b0+j*1024+(br^(h*32)));
            #pragma unroll
            for(int i=0;i<I;i++){
                #pragma unroll
                for(int j=0;j<J;j++){
                    dot(acc.v[i][j],a[i],b[j].x,b[j].z);
                    dot(acc.v[i][j]+4,a[i],b[j].y,b[j].w);
                }
            }
        }
    }

    __device__ __forceinline__ static void run(const V* x,const V* w,U* out,U buf,int rows) {
        int m=blockIdx.x*BM,n=blockIdx.y*BN;
        int warp=threadIdx.x/32,lane=threadIdx.x%32;
        int wm=warp/(BN/WN)*WM, wn=warp%(BN/WN)*WN;
        U ar=swizzle((wm+lane%16)*4+lane/16)*16;
        U br=swizzle((wn+lane%16)*4+lane/16)*16;
        #pragma unroll
        for(int it=0;it<S-1;it++) {
            load(buf,x,w,m,n,it,rows);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        Frag even={},odd={};
        U totals[I][J][4]={};
        #pragma unroll 1
        for(int g=0;g<(L+GROUP-1)/GROUP;g++) {
            if constexpr(GROUP<L) even=Frag{};
            #pragma unroll 6
            for(int u=0;u<GROUP;u++){
                int it=g*GROUP+u;
                if(it>=L)break;
                asm volatile("cp.async.wait_group %0;" :: "n"(S-2):"memory");
                if constexpr(T==32) __syncwarp(); else __syncthreads();
                if(it+S-1<L)load(buf,x,w,m,n,it+S-1,rows);
                asm volatile("cp.async.commit_group;" ::: "memory");
                U a0=buf+(it%S)*STAGE;
                if(DUAL && (u&1)) update(odd,a0,ar,br);
                else update(even,a0,ar,br);
            }
            if constexpr(GROUP<L) {
                #pragma unroll
                for(int i=0;i<I;i++){
                    #pragma unroll
                    for(int j=0;j<J;j++){
                        #pragma unroll
                        for(int p=0;p<4;p++){
                            float *a=even.v[i][j]+2*p;
                            if constexpr(INDEPENDENT){
                                U pair=pack(a[0],a[1]);
                                odd.v[i][j][2*p]+=__uint_as_float(pair<<16);
                                odd.v[i][j][2*p+1]+=__uint_as_float(pair & 0xffff0000u);
                            } else if constexpr(FP){
                                odd.v[i][j][2*p]+=a[0];
                                odd.v[i][j][2*p+1]+=a[1];
                            } else totals[i][j][p]=add_pair(totals[i][j][p],a[0],a[1]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for(int i=0;i<I;i++){
            #pragma unroll
            for(int j=0;j<J;j++){
                #pragma unroll
                for(int p=0;p<4;p++){
                    int r=m+wm+i*16+lane/4+(p%2)*8;
                    int c=n+wn+j*16+(lane%4)*2+(p/2)*8;
                    if(r<rows && (N%BN==0 || c<N)){
                        float *a=even.v[i][j]+2*p,*b=odd.v[i][j]+2*p;
                        U v;
                        if constexpr(DUAL) v=pack(a[0]+b[0],a[1]+b[1]);
                        else if constexpr(FP||INDEPENDENT) v=pack(b[0],b[1]);
                        else if constexpr(GROUP<L) v=totals[i][j][p];
                        else v=pack(a[0],a[1]);
                        out[(r*N+c)/2]=v;
                    }
                }
            }
        }
    }
};
#define ENTRY(name,bm,bn,wm,wn,s,k,n,ord) \
extern "C" __global__ __launch_bounds__(bm/wm*(bn/wn)*32) void name( \
const V *__restrict__ x,const V *__restrict__ w,U *__restrict__ out,int rows){ \
    extern __shared__ __align__(16) unsigned char buf[]; \
    Dense<bm,bn,wm,wn,s,k,n,ord>::run(x,w,out,(U)__cvta_generic_to_shared(buf),rows); \
}
