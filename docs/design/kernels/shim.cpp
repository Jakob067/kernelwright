// Fuehrt die .cu-Kernel auf der CPU aus (ein OS-Thread je GPU-Thread, Barriere = __syncthreads).
// Prueft Indizes und Synchronisation, NICHT GPU-Gleitkommagenauigkeit (expf ist hier glibc).
#include <barrier>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__ static
struct Dim { int x; };
static thread_local Dim blockIdx, threadIdx;
static std::barrier<>* bar;
static void __syncthreads() { bar->arrive_and_wait(); }
static float __int_as_float(unsigned i) { float f; std::memcpy(&f, &i, 4); return f; }
#include "relu_sched.cu"
#include "softmax_sched.cu"
template <class F> static void launch(int grid, int block, F f) {
  std::barrier<> b(block); bar = &b;
  std::vector<std::thread> ts;
  for (int t = 0; t < block; ++t) ts.emplace_back([=] {
    threadIdx.x = t;
    for (int g = 0; g < grid; ++g) { blockIdx.x = g; __syncthreads(); f(); __syncthreads(); }
  });
  for (auto& t : ts) t.join();
}
extern "C" void run_relu(const float* a, const float* b, const float* c, float* y) { launch(2048, 256, [=] { relu_sched(a, b, c, y); }); }
extern "C" void run_softmax(const float* x, float* y) { launch(64, KW_T, [=] { softmax_sched(x, y); }); }
