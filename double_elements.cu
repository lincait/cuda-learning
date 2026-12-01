#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

__global__ void double_elements(int *data, int n) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id < n) {
        data[id] *= 2;
    }
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

int main() {
    int h_data[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const int n = sizeof(h_data) / sizeof(h_data[0]);
    const size_t bytes = sizeof(h_data);
    int *d_data = nullptr;

    // 在显存分配空间，把输入复制过去
    check_cuda(cudaMalloc(&d_data, bytes));
    check_cuda(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice));

    // 根据数组长度自动计算块数
    const int threads_per_block = 4;
    const int blocks = (n + threads_per_block - 1) / threads_per_block;
    printf("blocks = %d\n", blocks);

    double_elements<<<blocks, threads_per_block>>>(d_data, n);
    check_cuda(cudaGetLastError());

    // 把结果复制回 CPU，再释放显存
    check_cuda(cudaMemcpy(h_data, d_data, bytes, cudaMemcpyDeviceToHost));
    check_cuda(cudaFree(d_data));

    for (int i = 0; i < n; ++i) {
        printf("%d ", h_data[i]);
    }
    printf("\n");
    return 0;
}