#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// A 是 m×k，B 是 k×n，结果 C 是 m×n
__global__ void matrix_mul(const int *a, const int *b, int *c,
                           int m, int k, int n) {
    // 根据二维线程坐标确定这个线程负责的输出行和列
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < n) {
        // 固定 A 的行和 B 的列，沿公共维度 k 累加
        int sum = 0;
        for (int i = 0; i < k; ++i) {
            sum += a[row * k + i] * b[i * n + col];
        }
        c[row * n + col] = sum;
    }
}

// CUDA 调用失败时打印错误并退出
void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA 错误：%s\n", cudaGetErrorString(status));
        exit(EXIT_FAILURE);
    }
}

int main() {
    const int m = 2;
    const int k = 3;
    const int n = 4;

    // 三个矩阵都按行连续存放
    const int h_a[m * k] = {
        1, 2, 3,
        4, 5, 6
    };
    const int h_b[k * n] = {
         7,  8,  9, 10,
        11, 12, 13, 14,
        15, 16, 17, 18
    };
    int h_c[m * n];

    // 三个矩阵大小不同，分别用 sizeof 计算所需字节数
    int *d_a = nullptr;
    int *d_b = nullptr;
    int *d_c = nullptr;
    check_cuda(cudaMalloc(&d_a, sizeof(h_a)));
    check_cuda(cudaMalloc(&d_b, sizeof(h_b)));
    check_cuda(cudaMalloc(&d_c, sizeof(h_c)));

    check_cuda(cudaMemcpy(d_a, h_a, sizeof(h_a), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(d_b, h_b, sizeof(h_b), cudaMemcpyHostToDevice));

    // 按输出矩阵 C 的列数 n 和行数 m 计算网格大小
    const dim3 threads(2, 2);
    const dim3 blocks(
        (n + threads.x - 1) / threads.x,
        (m + threads.y - 1) / threads.y
    );
    matrix_mul<<<blocks, threads>>>(d_a, d_b, d_c, m, k, n);
    check_cuda(cudaGetLastError());

    // 拷回计算结果，按行打印
    check_cuda(cudaMemcpy(h_c, d_c, sizeof(h_c), cudaMemcpyDeviceToHost));
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            printf("%4d", h_c[row * n + col]);
        }
        printf("\n");
    }

    check_cuda(cudaFree(d_a));
    check_cuda(cudaFree(d_b));
    check_cuda(cudaFree(d_c));
    return 0;
}