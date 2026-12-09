#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                        \
    do {                                                         \
        cudaError_t err__ = (call);                              \
        if (err__ != cudaSuccess) {                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",         \
                    __FILE__, __LINE__, cudaGetErrorString(err__)); \
            exit(EXIT_FAILURE);                                  \
        }                                                        \
    } while (0)


__global__ void vecAdd(float* A, float* B, float* C, int n){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n){
        C[i] = A[i] + B[i];
    }
}


int main(){
    const int n = 1024;
    const size_t bytes = n * sizeof(float);

    float *host_a = (float*)malloc(bytes);
    float *host_b =  (float*)malloc(bytes);
    float *host_c =  (float*)malloc(bytes);
    
    for(int i = 0 ; i < n; i++){
        host_a[i] = 1.0f * i;
        host_b[i] = 2.0f * i;
    }

    
    float *device_a, *device_b, *device_c;
    CHECK_CUDA(cudaMalloc(&device_a, bytes));
    CHECK_CUDA(cudaMalloc(&device_b, bytes));
    CHECK_CUDA(cudaMalloc(&device_c, bytes));

    CHECK_CUDA(cudaMemcpy(device_a, host_a, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_b, host_b, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads -1) / threads;
    vecAdd<<<blocks, threads>>>(device_a, device_b, device_c, n);
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaMemcpy(host_c, device_c, bytes, cudaMemcpyDeviceToHost));

    bool ok = true;
    for(int i = 0; i < n; i++){
        if(host_c[i] != host_a[i] + host_b[i]){
            ok = false;
            printf("mismatch at %d: got %f, want %f\n",
                   i, host_c[i], host_a[i] + host_b[i]);
            break;
        }
    }
    printf(ok ? "PASS\n":"FAIL\n");

    cudaFree(device_a);
    cudaFree(device_b);
    cudaFree(device_c);
    free(host_a);
    free(host_b);
    free(host_c);
    return ok ? 0 : 1;
}

