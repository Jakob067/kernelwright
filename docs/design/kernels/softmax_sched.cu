// softmax(x, dim=1), f32[64,1000]. Launch: grid 64, block KW_T (250), Unroll KW_U (4), KW_T*KW_U == 1000.
#ifndef KW_T
#define KW_T 250
#define KW_U 4
#endif
#ifndef KW_MAX
#define KW_MAX
__device__ __forceinline__ float kw_max(float a, float b) { return (a >= b || a != a) ? a : b; }
#endif
__device__ __forceinline__ float kw_add(float a, float b) { return a + b; }

// Schliesst eine Thread-Schleife mit carries: Baumreduktion ueber die Gruppe, Ergebnis an alle Threads.
// In Runde s schreiben nur Threads mit t % 2s == 0 und lesen t+s, das in dieser Runde niemand schreibt.
#define KW_GROUP_REDUCE(op, acc, sh)                                        \
  sh[t] = acc;                                                              \
  __syncthreads();                                                          \
  for (int s = 1; s < KW_T; s <<= 1) {                                      \
    if ((t & (2 * s - 1)) == 0 && t + s < KW_T) sh[t] = op(sh[t], sh[t + s]); \
    __syncthreads();                                                        \
  }                                                                         \
  acc = sh[0];

extern "C" __global__ void softmax_sched(const float* __restrict__ x, float* __restrict__ y) {
  __shared__ float sh_m[KW_T];
  __shared__ float sh_s[KW_T];
  const int g = blockIdx.x;
  const int t = threadIdx.x;
  float e[KW_U];

  float m = __int_as_float(0xff800000);  // -inf
#pragma unroll
  for (int u = 0; u < KW_U; ++u) m = kw_max(m, x[g * 1000 + u * KW_T + t]);
  KW_GROUP_REDUCE(kw_max, m, sh_m)

  float s_ = 0.0f;
#pragma unroll
  for (int u = 0; u < KW_U; ++u) {
    const float v4 = expf(x[g * 1000 + u * KW_T + t] - m);
    e[u] = v4;
    s_ += v4;
  }
  KW_GROUP_REDUCE(kw_add, s_, sh_s)

#pragma unroll
  for (int u = 0; u < KW_U; ++u) y[g * 1000 + u * KW_T + t] = e[u] / s_;
}
