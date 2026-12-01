# cuda-learning

CUDA 学习示例仓库，记录从线程/块基础到共享内存的练习程序。

| 文件 | 说明 |
| --- | --- |
| `hello.cu` | 在 GPU 上启动 2 个块、每块 4 个线程，打印各自的 block/thread 编号，演示 kernel 的启动方式。 |
| `vector_add.cu` | 向量加法，演示显存分配、主机与设备间的数据拷贝，以及 grid-stride 循环。 |
| `matrix_add.cu` | 矩阵加法，用二维线程网格（x 为列、y 为行）让每个线程计算一个元素。 |
| `matrix_mul.cu` | 矩阵乘法，每个线程沿公共维度累加，计算输出矩阵的一个元素。 |
| `double_elements.cu` | 把数组每个元素乘以 2，演示按数组长度自动计算块数并做边界检查。 |
| `shared_demo.cu` | 用 `__shared__` 共享内存和 `__syncthreads()` 实现块内求和，演示共享内存与线程同步。 |

## 编译运行

```bash
nvcc hello.cu -o hello
./hello
```

编译生成的可执行文件已在 `.gitignore` 中屏蔽，不会提交到仓库。
