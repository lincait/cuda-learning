#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// GPU 核函数：每个线程计算结果数组中的一个元素
__global__ void vector_add(const int *a, const int *b, int *c, int n) {
    // 当前线程负责的第一个数组下标
    int start = blockIdx.x * blockDim.x + threadIdx.x;

    // gridDim.x 是块数，blockDim.x 是每块线程数
    int stride = gridDim.x * blockDim.x;

    // 每循环一次，向后跳过总线程数
    for (int id = start; id < n; id += stride) {
        c[id] = a[id] + b[id];
    }
}

// 检查 CUDA 操作是否成功，出错时打印原因并退出
void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA 错误：%s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

int main() {
    // h_ 表示主机内存中的数组，CPU 可以直接读写
    const int n = 5;
    int h_a[n] = {1, 2, 3, 4, 5};
    int h_b[n] = {10, 20, 30, 40, 50};
    int h_c[n];
    const size_t bytes = sizeof(h_a);  // 一个数组的总字节数

    // d_ 表示设备指针，分配成功后指向 GPU 显存
    int *d_a = nullptr;
    int *d_b = nullptr;
    int *d_c = nullptr;

    // 把指针的地址传给 cudaMalloc，让它写回分配到的显存地址
    check_cuda(cudaMalloc(&d_a, bytes));
    check_cuda(cudaMalloc(&d_b, bytes));
    check_cuda(cudaMalloc(&d_c, bytes));

    // 只把两个输入数组拷进显存，结果数组 d_c 由 GPU 直接写入
    check_cuda(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    // 每块 4 个线程，块数向上取整，保证每个元素都有线程处理
    // const int threads_per_block = 4;
    // const int blocks = (n + threads_per_block - 1) / threads_per_block;
    // vector_add<<<blocks, threads_per_block>>>(d_a, d_b, d_c, n);
    vector_add<<<1, 3>>>(d_a, d_b, d_c, n);
    check_cuda(cudaGetLastError());  // 检查 kernel 启动是否出错

    // 把 GPU 的计算结果拷回主机，拷贝完成后 CPU 就可以读取 h_c
    check_cuda(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    for (int i = 0; i < n; ++i) {
        printf("%d ", h_c[i]);
    }
    printf("\n");

    // 释放 cudaMalloc 分配的三块显存
    check_cuda(cudaFree(d_a));
    check_cuda(cudaFree(d_b));
    check_cuda(cudaFree(d_c));
    return 0;
}