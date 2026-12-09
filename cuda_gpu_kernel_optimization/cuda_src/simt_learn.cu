/*
 * simt_learn.cu
 * NVIDIA CUDA Programming Guide 2.3: Writing SIMT Kernels
 * https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html
 *
 * 编译（RTX 5070 Ti / Blackwell SM120，CUDA 12.8+）：
 *   nvcc -O2 -std=c++17 -arch=sm_120 simt_learn.cu -o simt_learn
 * 运行：./simt_learn
 * 资源分析：nvcc -O2 -std=c++17 -arch=sm_120 -Xptxas=-v simt_learn.cu -o simt_learn
 # 可选：查看 PTX nvcc -O2 -std=c++17 -arch=sm_120 -ptx simt_learn.cu -o simt_learn.ptx
 *
 * 六个实战：1D VecAdd / 2D MatAdd / Warp & Divergence /
 *           Shared + Atomic Reduction / Constant Memory /
 *           Naive vs Padded Shared Memory Transpose / Occupancy
 *
 * 注意：程序需要 CUDA Toolkit + 支持 CUDA 的 NVIDIA GPU。
 */

#include <cuda_runtime.h>
#include <initializer_list>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call)                                                        \
  do {                                                                     \
    cudaError_t err = (call);                                              \
    if (err != cudaSuccess) {                                               \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                   cudaGetErrorString(err));                               \
      std::exit(EXIT_FAILURE);                                             \
    }                                                                      \
  } while (0)

void check_kernel(const char* name) {
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  std::printf("  %-25s : PASS\n", name);
}

// 1. Global memory + 1D indexing
__global__ void vec_add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

// 2. 2D Grid/Block -> matrix [row][col]
__global__ void mat_add(const float* a, const float* b, float* c,
                        int rows, int cols) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;  // x -> col
  int row = blockIdx.y * blockDim.y + threadIdx.y;  // y -> row
  if (row < rows && col < cols) {
    int i = row * cols + col;                        // Row-major
    c[i] = a[i] + b[i];
  }
}

// 3. SIMT: x linearizes fastest, every warp contains 32 threads.
// In a 2D block (8,8), the first warp consists of y=0..3, x=0..7.
__global__ void warp_demo(int* lanes, int* warp_ids, int* results) {
  int linear_tid = threadIdx.x + blockDim.x * threadIdx.y;
  int lane = linear_tid % warpSize;
  int warp = linear_tid / warpSize;
  lanes[linear_tid] = lane;
  warp_ids[linear_tid] = warp;
  // Neighboring lanes choose different paths => divergent branch.
  if ((lane & 1) == 0) {
    results[linear_tid] = 100 + lane;
  } else {
    results[linear_tid] = 200 + lane;
  }
}

// 4. Dynamic shared memory + block synchronization + atomic update.
__global__ void reduce_atomic(const float* in, float* sum, int n) {
  extern __shared__ float tile[];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + tid;
  tile[tid] = (i < n) ? in[i] : 0.0f;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) tile[tid] += tile[tid + stride];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(sum, tile[0]);
}

// 5. Constant memory: read-only to device kernels.
__constant__ float c_coeff[2];
__global__ void affine(const float* input, float* output, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) output[i] = c_coeff[0] * input[i] + c_coeff[1];
}

// 6. Coalescing + shared memory bank-conflict avoidance.
constexpr int TILE = 32;
constexpr int BLOCK_ROWS = 8;

__global__ void transpose_naive(const float* src, float* dst, int n) {
  int x = blockIdx.x * TILE + threadIdx.x; // source col
  int y = blockIdx.y * TILE + threadIdx.y; // source row
  for (int j = 0; j < TILE; j += BLOCK_ROWS) {
    int row = y + j;
    if (row < n && x < n) dst[x * n + row] = src[row * n + x];
  }
}

__global__ void transpose_tiled(const float* src, float* dst, int n) {
  // +1 padding: avoids 32-way shared-memory bank conflict for column access.
  __shared__ float tile[TILE][TILE + 1];

  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += BLOCK_ROWS) {
    if (x < n && y + j < n) tile[threadIdx.y + j][threadIdx.x] = src[(y+j)*n+x];
  }
  __syncthreads();

  // Swapped tile coordinates to make output writes coalesced.
  int out_col = blockIdx.y * TILE + threadIdx.x;
  int out_row = blockIdx.x * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += BLOCK_ROWS) {
    if (out_col < n && out_row + j < n)
      dst[(out_row + j) * n + out_col] = tile[threadIdx.x][threadIdx.y + j];
  }
}

float benchmark_transpose(const float* src, float* dst, int n, bool tiled) {
  dim3 block(TILE, BLOCK_ROWS);
  dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  for (int i = 0; i < 5; ++i) {
    if (tiled) transpose_tiled<<<grid, block>>>(src, dst, n);
    else       transpose_naive<<<grid, block>>>(src, dst, n);
  }
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaEventRecord(start));
  constexpr int REPS = 40;
  for (int i = 0; i < REPS; ++i) {
    if (tiled) transpose_tiled<<<grid, block>>>(src, dst, n);
    else       transpose_naive<<<grid, block>>>(src, dst, n);
  }
  CHECK(cudaEventRecord(stop));
  CHECK(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CHECK(cudaEventElapsedTime(&ms, start, stop));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  CHECK(cudaGetLastError());
  return ms / REPS;
}

void demo_vec_and_mat() {
  std::puts("\n[1] 1D vector add: global thread index");
  constexpr int N = 1000;
  std::vector<float> a(N, 1.0f), b(N, 2.0f), c(N);
  float *da, *db, *dc;
  CHECK(cudaMalloc(&da, N*sizeof(float)));
  CHECK(cudaMalloc(&db, N*sizeof(float)));
  CHECK(cudaMalloc(&dc, N*sizeof(float)));
  CHECK(cudaMemcpy(da, a.data(), N*sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(db, b.data(), N*sizeof(float), cudaMemcpyHostToDevice));
  vec_add<<<(N+255)/256, 256>>>(da, db, dc, N);
  check_kernel("vec_add");
  CHECK(cudaMemcpy(c.data(), dc, N*sizeof(float), cudaMemcpyDeviceToHost));
  for (float v : c) if (v != 3.0f) std::exit(EXIT_FAILURE);
  std::printf("  N=%d, grid=%d, block=256, c[999]=%.1f\n", N, (N+255)/256, c[999]);
  CHECK(cudaFree(da)); CHECK(cudaFree(db)); CHECK(cudaFree(dc));

  std::puts("\n[2] 2D matrix add: row <- y, col <- x");
  constexpr int R=128, C=128, SIZE=R*C;
  a.assign(SIZE,1.0f); b.assign(SIZE,2.0f); c.resize(SIZE);
  CHECK(cudaMalloc(&da,SIZE*sizeof(float)));
  CHECK(cudaMalloc(&db,SIZE*sizeof(float)));
  CHECK(cudaMalloc(&dc,SIZE*sizeof(float)));
  CHECK(cudaMemcpy(da,a.data(),SIZE*sizeof(float),cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(db,b.data(),SIZE*sizeof(float),cudaMemcpyHostToDevice));
  dim3 grid(16,16), block(8,8);
  mat_add<<<grid,block>>>(da,db,dc,R,C);
  check_kernel("mat_add");
  CHECK(cudaMemcpy(c.data(),dc,SIZE*sizeof(float),cudaMemcpyDeviceToHost));
  for (float v : c) if (v != 3.0f) std::exit(EXIT_FAILURE);
  // blockIdx=(2,1), threadIdx=(5,3): row=1*8+3=11, col=2*8+5=21
  int row = 1*block.y+3, col = 2*block.x+5;
  std::printf("  grid=(16,16), block=(8,8) -> %d blocks, %d threads\n",
              grid.x*grid.y, grid.x*grid.y*block.x*block.y);
  std::printf("  blockIdx=(2,1), threadIdx=(5,3) -> row=%d, col=%d, C[%d][%d]=%.1f\n",
              row,col,row,col,c[row*C+col]);
  CHECK(cudaFree(da)); CHECK(cudaFree(db)); CHECK(cudaFree(dc));
}

void demo_warp() {
  std::puts("\n[3] SIMT / warps / divergent branches");
  constexpr int N=64;
  int *d_lane, *d_warp, *d_out;
  CHECK(cudaMalloc(&d_lane,N*sizeof(int)));
  CHECK(cudaMalloc(&d_warp,N*sizeof(int)));
  CHECK(cudaMalloc(&d_out,N*sizeof(int)));
  warp_demo<<<1,dim3(8,8)>>>(d_lane,d_warp,d_out);
  check_kernel("warp_demo");
  int lane[N],warp[N],out[N];
  CHECK(cudaMemcpy(lane,d_lane,sizeof(lane),cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(warp,d_warp,sizeof(warp),cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(out,d_out,sizeof(out),cudaMemcpyDeviceToHost));
  for (int i : {0,7,8,31,32,63})
    std::printf("  linear_tid=%2d -> warp=%d, lane=%2d, result=%d\n",
                i,warp[i],lane[i],out[i]);
  std::puts("  lane parity splits a warp into different code paths (divergence).");
  CHECK(cudaFree(d_lane)); CHECK(cudaFree(d_warp)); CHECK(cudaFree(d_out));
}

void demo_reduction_and_occupancy(const cudaDeviceProp& prop) {
  std::puts("\n[4] Dynamic shared memory / __syncthreads / atomicAdd");
  constexpr int N=4096, BS=256;
  std::vector<float> in(N,1.0f);
  float *d_in, *d_sum;
  CHECK(cudaMalloc(&d_in,N*sizeof(float)));
  CHECK(cudaMalloc(&d_sum,sizeof(float)));
  CHECK(cudaMemcpy(d_in,in.data(),N*sizeof(float),cudaMemcpyHostToDevice));
  CHECK(cudaMemset(d_sum,0,sizeof(float)));
  reduce_atomic<<<(N+BS-1)/BS,BS,BS*sizeof(float)>>>(d_in,d_sum,N);
  check_kernel("reduce_atomic");
  float result=0;
  CHECK(cudaMemcpy(&result,d_sum,sizeof(float),cudaMemcpyDeviceToHost));
  std::printf("  sum=%.0f, expected=%d\n",result,N);
  if (result != N) std::exit(EXIT_FAILURE);

  int blocks_per_sm=0;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm,reduce_atomic,BS,BS*sizeof(float)));
  float theoretical = float(blocks_per_sm*BS) / prop.maxThreadsPerMultiProcessor;
  std::printf("maxThreadsPerMultiProcessor=%d, maxBlocksPerMultiProcessor=%d, "
       "sharedMemPerMultiprocessor=%zu, regsPerMultiprocessor=%d, CC=%d.%d\n",
       prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor,
       prop.sharedMemPerMultiprocessor, prop.regsPerMultiprocessor,
       prop.major, prop.minor);
  std::printf("  [Occupancy] theoretical blocks/SM=%d, theoretical occupancy=%.1f%%\n",
              blocks_per_sm,100.0f*theoretical);
  std::puts("  Occupancy is a resource limit estimate, not a speedup guarantee.");
  CHECK(cudaFree(d_in)); CHECK(cudaFree(d_sum));
}

void demo_constant() {
  std::puts("\n[5] Constant memory (__constant__) ");
  constexpr int N=128;
  float coeff[2]={2.0f,3.0f};
  CHECK(cudaMemcpyToSymbol(c_coeff,coeff,sizeof(coeff)));
  std::vector<float> host(N,4.0f), out(N);
  float *d_in,*d_out;
  CHECK(cudaMalloc(&d_in,N*sizeof(float)));
  CHECK(cudaMalloc(&d_out,N*sizeof(float)));
  CHECK(cudaMemcpy(d_in,host.data(),N*sizeof(float),cudaMemcpyHostToDevice));
  affine<<<1,128>>>(d_in,d_out,N);
  check_kernel("affine");
  CHECK(cudaMemcpy(out.data(),d_out,N*sizeof(float),cudaMemcpyDeviceToHost));
  std::printf("  2 * 4 + 3 = %.1f (expected 11)\n",out[0]);
  if (out[0] != 11.0f) std::exit(EXIT_FAILURE);
  CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out));
}

void demo_transpose() {
  std::puts("\n[6] Transpose: uncoalesced vs shared-memory padded tile");
  constexpr int N=1024;
  constexpr size_t BYTES=size_t(N)*N*sizeof(float);
  std::vector<float> in(size_t(N)*N), out(size_t(N)*N);
  for (size_t i=0;i<in.size();++i) in[i]=float(i % 127);
  float *d_src,*d_dst;
  CHECK(cudaMalloc(&d_src,BYTES)); CHECK(cudaMalloc(&d_dst,BYTES));
  CHECK(cudaMemcpy(d_src,in.data(),BYTES,cudaMemcpyHostToDevice));
  float naive=benchmark_transpose(d_src,d_dst,N,false);
  float tiled=benchmark_transpose(d_src,d_dst,N,true);
  CHECK(cudaMemcpy(out.data(),d_dst,BYTES,cudaMemcpyDeviceToHost));
  for (int r=0;r<N;++r) for (int c=0;c<N;++c)
    if (out[size_t(c)*N+r] != in[size_t(r)*N+c]) {
      std::fprintf(stderr,"transpose incorrect at (%d,%d)\n",r,c);
      std::exit(EXIT_FAILURE);
    }
  std::printf("  naive=%.4f ms, padded-shared=%.4f ms, measured ratio=%.2fx\n",
              naive,tiled,naive/tiled);
  std::puts("  Results depend on GPU, clocks, cache, compiler and workload.");
  CHECK(cudaFree(d_src)); CHECK(cudaFree(d_dst));
}

int main() {
  int device_count=0;
  CHECK(cudaGetDeviceCount(&device_count));
  if (!device_count) { std::fprintf(stderr,"No CUDA-capable GPU found.\n"); return 1; }
  cudaDeviceProp p{};
  CHECK(cudaGetDeviceProperties(&p,0));
  std::printf("GPU: %s | SM %d.%d | SM count=%d | warp=%d\n",
              p.name,p.major,p.minor,p.multiProcessorCount,p.warpSize);
  std::printf("SM max threads=%d | shared/SM=%zu bytes | registers/SM=%d\n",
              p.maxThreadsPerMultiProcessor,p.sharedMemPerMultiprocessor,
              p.regsPerMultiprocessor);
  demo_vec_and_mat();
  demo_warp();
  demo_reduction_and_occupancy(p);
  demo_constant();
  demo_transpose();
  std::puts("\nALL CHECKS PASSED (on this machine).\n");
  return 0;
}
