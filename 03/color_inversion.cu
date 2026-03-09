#include <cuda_runtime.h>

__global__ void invert_kernel(unsigned char* image, int width, int height) {
    int x = blockDim.x * blockIdx.x + threadIdx.x;
    int num_el = width * height;

    if (x < num_el) {

        int base = x * 4;

        for(int i = 0; i < 3; i++) {
            image[base+i] = 255 - image[base+i];
        }
    }


}
// image_input, image_output are device pointers (i.e. pointers to memory on the GPU)



extern "C" void solve(unsigned char* image, int width, int height) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (width * height + threadsPerBlock - 1) / threadsPerBlock;

    invert_kernel<<<blocksPerGrid, threadsPerBlock>>>(image, width, height);
    cudaDeviceSynchronize();
}
