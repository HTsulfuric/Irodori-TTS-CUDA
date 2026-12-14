// One-time table generation. The time grid and batch shapes match RF40.
OP(time_input)(BF *x, float time, int count) {
    INDEX;
    int col = i % 512;
    float freq = 1000.f * expf(-logf(10000.f) * (col % 256) / 256.f);
    float angle = fp(bf(time)) * freq;
    x[i] = bf(col < 256 ? cosf(angle) : sinf(angle));
}

// Channelwise weight normalization for both regular and transposed filters.
// The codec quantizes g and v before the FP32 norm. Use a fixed reduction tree.
OP(codec_norm)(const float* v, const float* gain, BF* out, int width) {
    __shared__ float squares[256];
    int lane = threadIdx.x, begin = blockIdx.x * width;
    float sum = 0.f;
    for (int j=lane; j<width; j+=256) {
        float value = fp(bf(v[begin+j]));
        sum += value*value;
    }
    squares[lane] = sum;
    __syncthreads();
    for (int stride=128; stride; stride>>=1) {
        if (lane < stride) squares[lane] += squares[lane+stride];
        __syncthreads();
    }
    float inv = 1.f/sqrtf(squares[0]);
    float g = fp(bf(gain[blockIdx.x]));
    for (int j=lane; j<width; j+=256)
        out[begin+j] = bf(g*fp(bf(v[begin+j]))*inv);
}

// 48 kHz <-> 44.1 kHz, ratio reduced by 300. Hann-windowed sinc,
// lowpass width 6, rolloff .99, zero-phase padding 7 at either end.
OP(sinc_table)(float* out, int src, int dst, int count) {
    INDEX;
    constexpr float pi = 3.14159265358979323846f;
    int tap = i%(src+14)-7, phase = i/(src+14);
    float t = (tap*(1.f/src)-phase*(1.f/dst))*145.53f;
    float angle = fminf(6.f,fmaxf(-6.f,t))*pi;
    float win = cosf(angle*(1.f/6.f)*.5f);
    float scale = src==160 ? .9095625f : .99f;
    out[i] = (angle==0.f ? 1.f : sinf(angle)/angle)*(win*win*scale);
}
