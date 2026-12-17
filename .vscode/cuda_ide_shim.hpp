// IDE-only CUDA declaration shim for clangd on hosts without the CUDA Toolkit
// (e.g. Apple Silicon macOS). Never compiled by NVRTC or nvcc — force-included
// solely via the repo root `.clangd` when inspecting header-free `*.cu` kernels.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __restrict__
#define __restrict__
#endif

struct uint3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
};

struct dim3 {
    unsigned int x;
    unsigned int y;
    unsigned int z;
};

extern const uint3 threadIdx;
extern const uint3 blockIdx;
extern const dim3 blockDim;
extern const dim3 gridDim;
extern const int warpSize;

void __syncthreads(void);
void __threadfence(void);
void __threadfence_block(void);
void __threadfence_system(void);

int atomicAdd(int* address, int val);
unsigned int atomicAdd(unsigned int* address, unsigned int val);
unsigned long long atomicAdd(unsigned long long* address, unsigned long long val);
float atomicAdd(float* address, float val);
double atomicAdd(double* address, double val);

double __fma_rn(double x, double y, double z);
float __fmaf_rn(float x, float y, float z);
float __fmaf_ieee_rn(float x, float y, float z);

template <typename T>
inline T __ldg(const T* ptr) { return *ptr; }
template <typename T>
inline T __ldcg(const T* ptr) { return *ptr; }
template <typename T>
inline T __ldca(const T* ptr) { return *ptr; }
template <typename T>
inline T __ldcs(const T* ptr) { return *ptr; }

template <typename T>
T __shfl_down_sync(unsigned int mask, T var, unsigned int delta, int width = 32);

using std::exp;
using std::fabs;
using std::fmax;
using std::fmin;
using std::isfinite;
using std::isnan;
using std::log;
using std::pow;
using std::sqrt;
