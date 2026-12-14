#include "bridge.cuh"
#include "ops.cuh"
#define OP(name) extern "C" __global__ void name
#define INDEX int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=count)return
#include "prepare.cuh"
// Per-index Philox4x32-10 with the same first normal as the CUDA generator.
// One thread per value for these short requests.
OP(noise)(BF* x,unsigned long long seed,int count) {
    INDEX;
    unsigned a=0,b=0,c=i,d=0,k=seed,l=seed>>32;
    for(int r=0;r<10;r++){
        unsigned p=__umulhi(0xCD9E8D57u,c)^b^k,q=__umulhi(0xD2511F53u,a)^d^l;
        b=0xCD9E8D57u*c;d=0xD2511F53u*a;a=p;c=q;k+=0x9E3779B9u;l+=0xBB67AE85u;
    }
    const float s=0x1p-32f,t=s*6.283185307179586f;
    float u=__fmaf_rn(a,s,0.5f*s),v=__fmaf_rn(b,t,0.5f*t);
    x[i]=bf(sqrtf(-2.f*logf(u))*__sinf(v));
}
OP(point)(const BF *x,const BF *y,BF *out,int size,int mode,int count){
    INDEX;
    float a=fp(x[i]),b=fp(y[i%size]),v=0;
    switch(mode){
      case 0:v=a+b;break;
      case 1:v=a*b;break;
      case 2:v=a/(1.f+expf(-a));break;
      case 3:v=tanhf(a);break;
      case 4:v=a/6.f;break;
      case 5:v=1.f+a;break;
      case 6:v=a/(1.f+expf(-a));v=fp(bf(v))*b;break;
      case 7:v=fp(bf(1.f/(1.f+expf(-a))))*b;break;
    }
    out[i]=bf(v);
}
OP(lnorm)(const BF *x,const BF *w,BF *y,int width,int weights,int center){
    __shared__ float t[128];
    int lane=threadIdx.x,base=blockIdx.x*width;
    float avg=0;
    for(int pass=1-center;pass<2;pass++){
        float sum=0;
        for(int j=lane;j<width;j+=128){
            float a=fp(x[base+j])-avg;
            sum+=pass?a*a:a;
        }
        t[lane]=sum;__syncthreads();
        for(int d=64;d;d/=2){if(lane<d)t[lane]+=t[lane+d];__syncthreads();}
        if(!pass){avg=t[0]/float(width);__syncthreads();}
    }
    float inv=rsqrtf(t[0]/float(width)+1e-5f);
    for(int j=lane;j<width;j+=128)y[base+j]=bf((fp(x[base+j])-avg)*inv*fp(w[(base+j)%weights]));
}
OP(mean)(const BF* x,BF* y,int rows,int count){
    INDEX;float v=0; for(int j=0;j<rows;j++)v+=fp(x[j*count+i]);y[i]=bf(fp(bf(v))/rows);
}
OP(rope)(const BF* x,BF* out,int pitch,int split,float theta,int count){
    INDEX; int f=i/768,h=i%768/64,j=i%64;
    int pair=split?j%32:j/2, odd=split?j/32:j%2;
    float s,c; sincosf(f*powf(theta,-float(pair)/32.f),&s,&c);
    int p=f*pitch+h*64+j;
    float a=fp(x[p]),b=fp(x[p+(odd?-1:1)*(split?32:1)]);
    if(split){s=fp(bf(s));c=fp(bf(c));out[i]=bf(a*c+(odd?b*s:-b*s));}
    else out[i]=bf(a*c+(odd?b*s:-b*s));
}
OP(geglu)(const BF* x,BF *z,int count){
    INDEX;int p=i/3072*6144+i%3072; float a=fp(x[p]);
    z[i]=bf(fp(bf(0.5f*a*(1.f+erff(a*0.7071067811865475f))))*fp(x[p+3072]));
}
// Softmax in FP32. Each block handles one query and one attention head.
OP(attend)(const BF* q,const BF* k,const BF* v,const BF* mask,BF* out,int n,int len,int dim,int vpitch,int local,int masked){
    extern __shared__ float scores[];
    int lane=threadIdx.x, head=blockIdx.x%(dim/64),row=blockIdx.x/(dim/64);
    int batch=row/n, pos=row%n, offset=head*64;
    __shared__ float sum[128];
    float best=-1e30f;
    for(int t=lane;t<len;t+=128){
        float val=0.f;
        if((masked && mask[batch*len+t]!=0) || (local && abs(pos-t)>64))val=-1e30f;
        else {
            #pragma unroll
            for(int j=0;j<64;j++)val=__fmaf_rn(fp(q[row*dim+offset+j]),fp(k[(batch*len+t)*dim+offset+j]),val);
            val*=0.125f;
        }
        scores[t]=val;best=fmaxf(best,val);
    }
    sum[lane]=best;__syncthreads();
    for(int j=64;j;j>>=1){if(lane<j)sum[lane]=fmaxf(sum[lane],sum[lane+j]);__syncthreads();}
    best=sum[0];__syncthreads();float z=0;
    for(int t=lane;t<len;t+=128){scores[t]=expf(scores[t]-best);z+=scores[t];}
    sum[lane]=z;__syncthreads();
    for(int j=64;j;j>>=1){if(lane<j)sum[lane]+=sum[lane+j];__syncthreads();}
    if(lane<64){
        float a=0;
        for(int t=0;t<len;t++)a=__fmaf_rn(scores[t],fp(v[(batch*len+t)*vpitch+offset+lane]),a);
        out[row*dim+offset+lane]=bf(a/sum[0]);
    }
}
OP(act)(const BF* x,const BF* alpha,BF* out,int t,int kind,int count){
    INDEX;float a=fp(alpha[i/t]),v=fp(x[i]);
    if(kind){out[i]=bf(v+a);return;}
    float s=sinf(a*v);
    out[i]=bf(__fmaf_rn(s*s,1.f/(a+9.968061931431293e-10f),v));
}
// Build [features, 32 carrier copies, 32 message copies] directly in NCHW.
// The linear projection is of a one-hot symbol; only bins 0..1023 carry it.
OP(scmerge)(const float* features,const float* carrier,const float* weight,
            const float* bias,float* out,int width,unsigned long long payload){
    int i=blockIdx.x*blockDim.x+threadIdx.x,c=blockIdx.y;
    int size=2049*width;
    if(i>=size)return;
    int dst=c*size+i;
    float v=0.f;
    if(c<32) v=features[dst];
    else if(c<64) v=carrier[i];
    else if(i<1024*width){
        int f=i/width, j=(i%width)%21;
        int sym=j==20?0:1+int((payload>>(38-2*j))&3ull);
        v=weight[f*5+sym]+bias[f];
    }
    out[dst]=v;
}
// Use the full grid for elementwise work. Only the two reductions keep
// the original single-CTA, 256-lane summation order for each channel.
OP(scvalue)(float* x,const float* gate,const float* b,const float* gb,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x,c=blockIdx.y;
    if(j>=n)return;
    int i=c*n+j;
    x[i]=(x[i]+b[c])*(1.f/(1.f+expf(-(gate[i]+gb[c]))));
}
OP(scstats)(const float* x,float* stats,int n){
    __shared__ float sums[256];
    int c=blockIdx.x,lane=threadIdx.x;
    float avg=0.f;
    for(int step=0;step<2;step++){
        float acc=0;
        #pragma unroll 8
        for(int j=lane;j<n;j+=256){
            float a=x[c*n+j];
            if(step==0)acc+=a;
            else{float v=a-avg;acc+=v*v;}
        }
        sums[lane]=acc;__syncthreads();
        for(int d=128;d;d/=2){if(lane<d)sums[lane]+=sums[lane+d];__syncthreads();}
        if(!step){avg=sums[0]/n;__syncthreads();}
    }
    if(!lane){
        stats[2*c]=avg;
        stats[2*c+1]=rsqrtf(sums[0]/n+1e-5f);
    }
}
OP(scapply)(float* out,const float* stats,const float* w,const float* bias,int n){
    int j=blockIdx.x*blockDim.x+threadIdx.x,c=blockIdx.y;
    if(j>=n)return;
    int i=c*n+j;
    out[i]=(out[i]-stats[2*c])*stats[2*c+1]*w[c]+bias[c];
}

// Packed projection stores [row, Q | K | V | gate]. Match point(mode=7)
// including the intermediate BF16 rounding of the sigmoid.
OP(packed_gate)(const BF* qkvg,const BF* y,BF* out,int count){
    INDEX;
    float gate=fp(qkvg[(i/1280)*5120+3840+i%1280]);
    out[i]=bf(fp(bf(1.f/(1.f+expf(-gate))))*fp(y[i]));
}
#include "attn.cuh"
