#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// 每个 GPU 线程负责计算矩阵中的一个元素
__global__ void matrix_add(const int *a, const int *b, int *c,
                           int rows, int cols) {
    // x 对应列，y 对应行
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // 行号和列号都有效时，才能访问矩阵
    if (row < rows && col < cols) {
        // 按行连续存放，每跨过一行就跳过 cols 个元素
        int id = row * cols + col;
        c[id] = a[id] + b[id];
    }
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA 错误：%s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

int main() {
    const int rows = 3;
    const int cols = 5;

    // 用一维数组存放矩阵，每一行的元素连续排列
    int h_a[rows * cols] = {
         1,  2,  3,  4,  5,
         6,  7,  8,  9, 10,
        11, 12, 13, 14, 15
    };
    int h_b[rows * cols] = {
        10, 10, 10, 10, 10,
        20, 20, 20, 20, 20,
        30, 30, 30, 30, 30
    };
    int h_c[rows * cols];
    const size_t bytes = sizeof(h_a);

    // 分配三块显存，把两个输入矩阵拷到 GPU
    int *d_a = nullptr;
    int *d_b = nullptr;
    int *d_c = nullptr;
    check_cuda(cudaMalloc(&d_a, bytes));
    check_cuda(cudaMalloc(&d_b, bytes));
    check_cuda(cudaMalloc(&d_c, bytes));
    check_cuda(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    // 每个块在 x 方向有 4 个线程，在 y 方向有 2 个线程
    const dim3 threads(4, 2);

    // 列方向和行方向分别向上取整，算出各自需要的块数
    const dim3 blocks(
        (cols + threads.x - 1) / threads.x,
        (rows + threads.y - 1) / threads.y
    );
    matrix_add<<<blocks, threads>>>(d_a, d_b, d_c, rows, cols);
    check_cuda(cudaGetLastError());

    // 把结果拷回主机，按矩阵的行和列打印
    check_cuda(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            printf("%4d", h_c[row * cols + col]);
        }
        printf("\n");
    }

    check_cuda(cudaFree(d_a));
    check_cuda(cudaFree(d_b));
    check_cuda(cudaFree(d_c));
    return 0;
}