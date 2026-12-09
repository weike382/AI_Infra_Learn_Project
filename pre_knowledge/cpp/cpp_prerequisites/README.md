# CUDA C++17 前置知识练习

目标：能够读懂 CUDA CHECK 宏、指针、内存生命周期、模板、Lambda、编译链接与 Benchmark。01–15 是独立 CPU 程序，16 是多文件工程，17–20 是 GPU 程序。代码为教学示例，不是生产级库。

## 环境和运行

WSL Ubuntu: `sudo apt install build-essential cmake gdb`。CPU 单文件：

```bash
g++ -std=c++17 -O0 -g -Wall -Wextra -Wpedantic 06_macros.cpp -o /tmp/macros
/tmp/macros
/tmp/macros --fail  # 预期故意失败，退出码非零
```

全量 CPU 构建测试：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

GPU 单文件（需支持 sm_120 的 NVCC）：

```bash
nvcc -O3 -lineinfo -std=c++17 -arch=sm_120 20_cuda_benchmark.cu -o /tmp/cuda_bench
/tmp/cuda_bench
```

GPU CMake（需兼容 Blackwell 的 CMake/NVCC 组合）：

```bash
cmake -S . -B build-gpu -DBUILD_CUDA_LESSONS=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release
cmake --build build-gpu -j2
ctest --test-dir build-gpu --output-on-failure
```

## 18 天学习路线

| 日 | 文件 | 实验任务 |
|---|---|---|
| 1–2 | 01–03 | 类型、位运算、循环、函数；解释 N、lane、warp、ceil_div |
| 3–4 | 04–05 | 指针、二级指针、引用、二维数组；手算字节偏移和 Bank |
| 5 | 06 | 宏展开、#x、__FILE__、__LINE__、do while；运行失败分支 |
| 6–7 | 07、12 | malloc/free、new/delete、vector、RAII；理解所有权 |
| 8–9 | 08–10、13–14 | constexpr、STL、Lambda、移动、对齐 |
| 10–11 | 11、15 | 模板参数、static_assert、if constexpr、CPU 分层归约 |
| 12–13 | 16 | 预处理、编译、汇编、链接、静态库、调试 |
| 14–15 | CMakeLists | target、include、link、CTest、可选 CUDA |
| 16–18 | 17–20 | CUDA 错误检查、显存 RAII、模板 kernel、CUDA Event |

## 宏展开与编译流程

```bash
g++ -E 06_macros.cpp > /tmp/macros.ii
grep -n 'fake_api(false)' /tmp/macros.ii
g++ -S -O0 06_macros.cpp -o /tmp/macros.s
g++ -c -g 06_macros.cpp -o /tmp/macros.o
g++ /tmp/macros.o -o /tmp/macros
```

多文件手工构建（在项目根目录）：

```bash
g++ -std=c++17 -I16_build_link/include -c 16_build_link/src/reduce.cpp -o /tmp/reduce.o
ar rcs /tmp/libcpu_reduce.a /tmp/reduce.o
g++ -std=c++17 -I16_build_link/include 16_build_link/main.cpp /tmp/libcpu_reduce.a -o /tmp/link_demo
/tmp/link_demo
nm -C /tmp/libcpu_reduce.a
g++ -std=c++17 -fPIC -shared -I16_build_link/include 16_build_link/src/reduce.cpp -o /tmp/libcpu_reduce.so
```

调试：`gdb /tmp/macros`，输入 `break main`、`run`、`next`、`print argc`、`quit`。

```bash
g++ -std=c++17 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer 07_memory.cpp -o /tmp/memory_san
/tmp/memory_san
```

## 复习验收

不看答案解释 `cudaMalloc(&x,N*sizeof(float))`、`const float*`、`[&]`、`template<int B>`、`static_assert`、`#x`、`do while(0)`、`std::move`、`target_link_libraries`。独立重写 20 的错误检查与计时函数，确保每轮 Atomic 清零；计时包含清零。GPU 例子需要在本机实际验证。

参考：AIInfraGuide 编程语言基础；C++ Core Guidelines；CMake 官方 Tutorial。课程及示例为原创教学改编。
