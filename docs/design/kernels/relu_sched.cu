// relu(a*b + c), f32[512,1024] flachgeklopft. Launch: grid 2048, block 256.
#ifndef KW_MAX
#define KW_MAX
__device__ __forceinline__ float kw_max(float a, float b) { return (a >= b || a != a) ? a : b; }
#endif

extern "C" __global__ void relu_sched(const float* __restrict__ a, const float* __restrict__ b,
                                      const float* __restrict__ c, float* __restrict__ y) {
  const int g = blockIdx.x;
  const int t = threadIdx.x;
  const int i0 = g * 256 + t;
  const float v0 = a[i0];
  const float v1 = b[i0];
  const float v2 = c[i0];
  const float v3 = v0 * v1;
  const float v4 = v3 + v2;
  const float v6 = kw_max(v4, 0.0f);
  y[i0] = v6;
}
