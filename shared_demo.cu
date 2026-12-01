#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

constexpr int threads_per_block = 4;

__global__ void block_sum() {
    // 用 __shared__ 声明数组后，每个线程块有自己的一份数组，同块线程都能读写
    // 每个线程块分配一个数组，块内所有线程共享这 4 个元素
    __shared__ int values[threads_per_block];

    int local_id = threadIdx.x;
    int global_id = blockIdx.x * blockDim.x + threadIdx.x;

    // 每个线程写自己的位置，写入值从 1 开始编号
    values[local_id] = global_id + 1;

    // __syncthreads() 让块内线程在这里会合，保证同步前写入的数据对同块线程可见
    // 等同一个块里的 4 个线程都写完，再开始读取
    __syncthreads();

    // 每个块只由块内的 0 号线程求和并打印
    if (local_id == 0) {
        int sum = 0;
        for (int i = 0; i < threads_per_block; ++i) {
            sum += values[i];
        }
        printf("block %u: sum = %d\n", blockIdx.x, sum);
    }
}

// 检查 CUDA 操作是否成功
void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA 错误：%s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

int main() {
    // 启动 2 个块，每块 4 个线程
    block_sum<<<3, threads_per_block>>>();
    check_cuda(cudaGetLastError());

    // CPU 等待 GPU 完成，确保 GPU 的打印输出可见
    check_cuda(cudaDeviceSynchronize());
    return 0;
}