# CUDA 最小编程基础
目标：独立读写、编译、调试基础 CUDA C++ kernel。C++17 / Python 3.10+ / Linux，默认 CPU 构建，无第三方 Python 依赖。

| 日 | 必修文件 | 验收 |
|---|---|---|
|1|cpp/01、02、03|解释位移、取模、函数、值与引用传参|
|2|cpp/04、05|解释 &x、*x、二级指针、行主序和字节偏移|
|3|cpp/06|手写 CHECK 宏，验证正常和错误分支，查看预处理|
|4|cpp/07、08、09、12|内存配对释放、vector.data、constexpr、RAII|
|5|cpp/10、11、15|手写 lambda、非类型模板及 CPU grid-stride 求和|
|6|python/01_basics.py、test_basics.py|对象引用、函数、异常、正确性测试|
|7|python/02_benchmark.py|运行程序、解析日志、统计中位数、JSON|
|8|system/check_env.sh、build_link/、CMakeLists.txt|独立预处理、编译链接、CMake 构建|
|9|system/debug_demo.cpp、Git 命令|GDB 断点、变量检查、修复错误并查看 diff|
|10|cuda/17、19、20|错误检查、模板 kernel、CUDA Event 计时、归约验证|

## 运行
Ubuntu/WSL2 已有 CUDA 的情况下不重装驱动。可按缺失情况安装 CPU 工具：`sudo apt install build-essential cmake gdb git python3-venv unzip`。
```bash
bash system/check_env.sh
bash system/build_cpu.sh
./build/06_macros
./build/06_macros --fail # 故意返回非零
 g++ -E cpp/06_macros.cpp > /tmp/macros.ii
 grep -n 'fake_api(false)' /tmp/macros.ii
python3 python/01_basics.py
(cd python && python3 -m unittest -v)
python3 python/02_benchmark.py --log python/sample.log
```
宏 `#define CHECK(x)`：预处理替换参数，`#x` 字符串化，`__FILE__`/`__LINE__` 记录位置，`do ... while(0)` 形成单条语句，表达式仅求值一次。不要用带副作用的参数调用重复求值的平方宏。

## Linux 工具练习
```bash
pwd; ls -lh; df -h; free -h
ps -ef | head
command -v nvcc; nvcc --version; nvidia-smi
# 预处理、编译、链接
 g++ -std=c++17 -E cpp/06_macros.cpp -o /tmp/macros.ii
 g++ -std=c++17 -S /tmp/macros.ii -o /tmp/macros.s
 g++ -c /tmp/macros.s -o /tmp/macros.o
 g++ /tmp/macros.o -o /tmp/macros
nm -C build/build_link/libcpu_reduce.a
ldd build/06_macros
# GDB：程序有故意的逻辑错误
 g++ -g -O0 system/debug_demo.cpp -o /tmp/debug_demo
 gdb /tmp/debug_demo
```
GDB 内输入：`break sum`, `run`, `print n`, `list`, `next`, `backtrace`, `quit`。定位 n=3，改为4，重新编译，期望10。
Git 在独立练习目录（避免影响已有仓库）执行 `git init; git add .; git status; git commit -m 'Add CUDA foundation exercises'`，修改代码后 `git diff; git switch -c practice`。如未设置身份，先配置自己的 Git 用户名和邮箱。
Python 环境：`python3 -m venv .venv; source .venv/bin/activate; python -m pip --version`。必修无需安装包。

## CUDA 验收
```bash
bash system/build_gpu.sh # 默认 SM120，可 CUDA_ARCH=其他架构修改
./build-gpu/17_cuda_check
./build-gpu/19_cuda_templates
./build-gpu/20_cuda_benchmark
python3 python/02_benchmark.py --exe build-gpu/20_cuda_benchmark --rounds 3
# 或分析已有四种归约的输出日志：--log 路径
```
单文件：`nvcc -O3 -lineinfo -std=c++17 -arch=sm_120 cuda/20_cuda_benchmark.cu -o /tmp/reduce && /tmp/reduce`。
CUDA 示例包括显存 RAII 头文件、模板、错误检查及 warp atomic benchmark；清零包含在计时内。Python perf_counter 只测 host 进程时间，CUDA Event 用于 GPU 计时。

## 选学（不阻塞 CUDA）
- `python3 optional/async_demo.py`：async/await 与 I/O 等待。
- `python3 optional/profile_demo.py`：cProfile 函数级 CPU 分析，不测 GPU kernel。
- pybind11：在 venv 内 `python -m pip install pybind11`，执行 `cmake -S optional -B build-binding -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DPython_EXECUTABLE="$(command -v python)"`，再 `cmake --build build-binding`，`PYTHONPATH=build-binding python -c 'import min_reduce; print(min_reduce.sum([1,2,3]))'`。需要 Python 开发头文件；list 转 vector 会复制，不是零拷贝 GPU 绑定。
- Docker（CPU 示例）：`docker build -f optional/Dockerfile -t cuda-min-cpu .`，`docker run --rm cuda-min-cpu`。GPU 容器不是本阶段要求。WSL2 使用 Windows NVIDIA 驱动，不在 WSL 内另装 Linux 显卡驱动。

## 验证状态
CPU CMake/CTest 15/15；Python unittest 5/5，日志解析和 asyncio/cProfile 示例运行成功。CUDA、GDB 交互、Docker 构建、pybind11 扩展未实机验证。CPU 示例复用上一版代码并筛选，Python 与系统脚本新增。sample.log 来自本次对话中的既有实验数据，仅用于练习解析。

## 参考
AIInfraGuide 第一章：https://caomaolufei.github.io/AIInfraGuide/prerequisites/

Python：https://docs.python.org/3/tutorial/  https://docs.python.org/3/reference/datamodel.html  https://docs.python.org/3/library/asyncio.html  https://docs.python.org/3/library/profile.html

pybind11：https://pybind11.readthedocs.io/

GDB：https://sourceware.org/gdb/documentation/

Git：https://git-scm.com/doc

Docker：https://docs.docker.com/

CUDA：https://docs.nvidia.com/cuda/cuda-installation-guide-linux/

C++ Guidelines：https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines

CMake：https://cmake.org/cmake/help/latest/guide/tutorial/
