# Online Softmax 到 FlashAttention：核心状态更新

对单个 query 行，设当前处理到的 K/V tile 的 attention scores 为 `s_j`，对应 Value 为 `V_j`。维护：

- `m`：已处理 score 的最大值
- `l`：以 `m` 为基准的指数和
- `acc`：以 `m` 为基准的加权 Value 累加向量

处理新 tile：

\[
m' = \max(m, \max_j s_j), \quad \alpha = e^{m-m'}
\]

\[
p_j = e^{s_j-m'}
\]

\[
l' = \alpha l + \sum_j p_j
\]

\[
acc' = \alpha acc + \sum_j p_j V_j
\]

所有 tile 处理完成后：

\[
O = acc/l
\]

这使得 Attention 不必先把完整的 `QK^T` 和 Softmax 矩阵写回 HBM，再读取它们计算 `P V`。FlashAttention 通过 tile 化 Q/K/V、片上 SRAM/Shared Memory 数据复用，以及 Online Softmax 状态更新，减少 HBM 与片上存储之间的数据往返。完整实现还需要矩阵乘法 Tile、线程块/warp 分工、Mask、Dropout（训练时）、因果边界及数值精度等内容；本目录的 `.cuh` 仅演示状态递推，不是完整 FlashAttention。
