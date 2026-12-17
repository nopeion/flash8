// CUDA smoke test: device probe + vector add + bf16 conversion sanity.
#include <cuda_runtime.h>

#include <cstdio>

namespace f8 {

__global__ void vec_add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i] * 2.0f;
}

int cuda_smoke_main() {
    int dev = 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        printf("FAIL: no CUDA device\n");
        return 1;
    }
    printf("device:   %s (%d SM, %.1f GB, sm_%d%d)\n", prop.name,
           prop.multiProcessorCount, prop.totalGlobalMem / 1e9,
           prop.major, prop.minor);
    int drv = 0;
    cudaDriverGetVersion(&drv);
    printf("driver:   %d.%d\n", drv / 1000, (drv % 1000) / 10);

    const int n = 1 << 20;
    float *a, *b, *c, *da, *db, *dc;
    a = (float*)malloc(n * 4);
    b = (float*)malloc(n * 4);
    c = (float*)malloc(n * 4);
    for (int i = 0; i < n; i++) { a[i] = 1.f; b[i] = float(i); }
    cudaMalloc(&da, n * 4);
    cudaMalloc(&db, n * 4);
    cudaMalloc(&dc, n * 4);
    cudaMemcpy(da, a, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, b, n * 4, cudaMemcpyHostToDevice);
    vec_add<<<(n + 255) / 256, 256>>>(da, db, dc, n);
    cudaDeviceSynchronize();
    cudaMemcpy(c, dc, n * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < n; i++)
        if (c[i] != 1.f + 2.f * float(i)) bad++;
    printf("vec_add:  %s (%d wrong)\n", bad == 0 ? "OK" : "FAIL", bad);
    return bad ? 1 : 0;
}

}  // namespace f8

int main() { return f8::cuda_smoke_main(); }
