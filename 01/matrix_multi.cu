#include <cuda_runtime.h>

__global__ void matrix_multiplication_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    //specify threads + idx
    int m = blockDim.y * blockIdx.y + threadIdx.y; // row level
    int k = blockDim.x * blockIdx.x + threadIdx.x; // column level
    
    // specify boundaries
    if (k < K && m < M) {
        float sum = 0;

        for(int i = 0; i < N; i++) {
            sum += A[m * N + i] * B[i * K + k];
        }

        C[m * K + k] = sum;
    }                                                                    
}

// A, B, C are device pointers (i.e. pointers to memory on the GPU)
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((K + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (M + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matrix_multiplication_kernel<<<blocksPerGrid, threadsPerBlock>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
}
