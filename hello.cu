#include <stdio.h>
#include <cuda_runtime.h>

__global__ void hello_gpu() {
   
	int id = blockIdx.x * blockDim.x + threadIdx.x;
     	printf("block=%u, thread=%u, id=%d\n", blockIdx.x, threadIdx.x, id);
}

int main() {
    printf("Hello from CPU\n");
    hello_gpu<<<2, 4>>>();

    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) {
        status = cudaDeviceSynchronize();
    }
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        return 1;
    }
    return 0;
}
