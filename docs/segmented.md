# 可配置分段长度的 Riccati 求解器

`src/batch_or_time_mpc/segmented.py` 实现了一族时变 LQ 求解器，用段长 L 在串行 Riccati 递推与时间维并行扫描之间连续取值，段间合并有四种实现。问题形式为

$$\min \sum_{t=0}^{N-1}\Big(\tfrac12 x_t^\top Q_t x_t + q_t^\top x_t + \tfrac12 u_t^\top R_t u_t + r_t^\top u_t + x_t^\top M_t u_t\Big) + \tfrac12 x_N^\top Q_N x_N + q_N^\top x_N,$$

约束为 $x_{t+1} = A_t x_t + B_t u_t + c_{t+1}$、$x_0 = c_0$，数据结构为 `lq.LQProblem`。

```python
from batch_or_time_mpc.segmented import make_segmented
solve = make_segmented(L=8, mode="scan")      # mode: "serial" | "scan" | "schur" | "schur_cr"
states, controls = solve(batch)               # batch: 带批量维的 LQProblem
```

`make_segmented` 返回对批量维 vmap 并 jit 编译后的函数，输入输出与 mpx 两个求解器的封装（`measurement.make_solvers`）一致，可以直接放进计时网格或替换闭环中的求解器。L 大于 N 时按 N 处理；L 不整除 N 时，在终端代价之前补上无代价的恒等步（A=I，B=0，R=I），最优解不变，输出时截去。

## 算法

每一步先消去交叉项（令 $u = v - R^{-1}M^\top x$），写成条件值函数

$$V(x, y) = \tfrac12 x^\top J x + \eta^\top x + \max_\lambda \big[\lambda^\top (F x + b - y) - \tfrac12 \lambda^\top C \lambda\big],$$

其中 $F = A - BR^{-1}M^\top$，$b = c - BR^{-1}r$，$C = BR^{-1}B^\top$，$J = Q - MR^{-1}M^\top$，$\eta = q - MR^{-1}r$。V(x, y) 是从 x 出发、一步后到达 y 的最小代价，(F, b, C, η, J) 称为该步的元素。相邻区间的元素可以合并为覆盖两者的元素，这一运算满足结合律（Särkkä 与 García-Fernández 2023 的时间并行 LQ 基于同一表示，mpx 的 scan 也采用这种元素）。合并需要求解以 I + CJ 为系数的线性方程组，实现中用 LU 分解求解，不显式求逆。

时域分成 K = ⌈N/L⌉ 段后，求解分四个阶段。

1. 段摘要：各段同时把段内 L 个元素从后往前依次合并，得到段首状态与段末状态之间的条件值函数。合并方向与 Riccati 递推一致，在 FP32 下比从前往后合并精度明显更好（h1、N=128、L=16 的 32 道参考题中，通过数由 16 道提高到 32 道）。
2. 段末值函数：从终端代价出发，把各段摘要依次作用上去，得到每段段末的值函数 $\tfrac12 x^\top P x + p^\top x$。
3. 段内 Riccati：各段同时从段末值函数出发做标准 Riccati 递推，$R + B^\top P B$ 用 Cholesky 分解，得到每一步的反馈 $u_t = K_t x_t + k_t$。
4. 正向恢复：各段同时把段内的闭环仿射映射复合起来，跨段求出每段的起始状态，再由各段同时向前展开。

第 2、4 阶段跨段进行，`serial` 按段依次计算（K 步），`scan` 用结合扫描（`jax.lax.associative_scan`，深度 O(log K)）。L = N 时只有一段，第 1、2 阶段为空，第 4 阶段直接展开，求解器就是标准的串行 Riccati 递推，与 mpx 串行求解器做的运算相同；L = 1 时第 1 阶段为空，第 2、4 阶段是对全部 N 步的并行扫描。

`schur` 与 `schur_cr` 在第 1 阶段之后改用 Schur 补的形式。段摘要相当于消去段内变量后的 Schur 补，未知量只剩各段边界状态 $z_k$ 与段末约束的乘子 $\lambda_k$，它们满足块三对角的降阶 KKT 方程组

$$z_{k+1} = F_k z_k + b_k - C_k \lambda_k,\qquad \lambda_{k-1} = J_k z_k + \eta_k + F_k^\top \lambda_k,\qquad \lambda_{K-1} = Q_N z_K + q_N .$$

`schur` 用块 LU 消元（块追赶法）按段依次求解，`schur_cr` 用块循环约化求解，深度为 O(log K)。乘子 $\lambda_k$ 是全问题的剩余代价在段末状态处的梯度，因此每段在已知起点 $z_k$ 和线性终端代价 $\lambda_k^\top x$ 的条件下各自求解并展开，结果就是全问题在该段上的解。段内的终端二次项为零，$R + B^\top P B$ 在段内不一定正定（go2_inv 消元后的状态代价不定），这一步的增益用 LU 分解求解。

## 正确性

测试题为负载集（四旋翼、srbd、go2_inv、go2、h1，n = 12 至 75，N = 16 至 512）中每个（机器人，N）的 32 道参考题，参考解为 FP64 稀疏 KKT 解。判据与 mpx 基线相同：状态与控制轨迹相对参考解的误差都不超过 1% 才算通过。分段长度扫描中，每个求解器配置在计时前都在参考题上校验一次，覆盖全部负载、两种精度、四种段间方式和 L ∈ {1, 2, 4, …, 512}。

FP64 下全部配置通过，分段求解器的最大相对误差为 4e-6。FP32 下的失败集中在两类情形。第一类是 h1（KKT 条件数约 1e13）的短段：L ≤ 4 时四种方式在 N ≥ 25 的部分配置上各有 1 至 4 道题超过 1%，原因是短段时元素合并在整个计算中占主导，舍入误差随条件数放大；mpx scan 在同样的负载上失败更多（N = 64 至 512 时 32 道中只通过 19 至 24 道）。L ≥ 8 时 h1 全部通过。第二类是 go2_inv 在 N ≥ 128 时的个别题目：段长为 4 至 256 的部分配置上各有 1 道题（个别配置 2 道）超过 1%，`schur` 在 L = 1 时有 2 至 3 道；串行 Riccati（L = N）与 mpx 串行全部通过。四旋翼、srbd、go2 在 FP32 下全部通过。逐项结果见 `accuracy.txt`。

## 分段长度与效率

在 Lab010 服务器（单卡 RTX 4090）上，对每个（负载，N，精度）和批量 B ∈ {1, 4, 16, 64, 256, 1024, 4096}，分段求解器的全部方式与段长和 mpx 两个求解器在同一进程中交替计时，完整求解时间（反向递推加正向恢复）取中位数。下文的"加速比"指通过精度校验的较快 mpx 求解器的时间除以通过校验的最优分段配置的时间。L = N 的计时来自单独一轮只含 L = N 与 mpx 两个求解器的测量；两轮中 mpx 串行在同一配置上的耗时之比中位数为 0.999（5% 至 95% 分位为 0.99 至 1.08），两轮数据可以直接比较。显存边界附近有 5 个配置在一轮中能运行、在另一轮中显存不足，这些配置的 mpx 串行也取自 L = N 那一轮（见 `drift.txt`）。

段间方式中 `scan` 几乎总是最快：在 L < N 的最优配置里，B ≤ 16 时它占绝大多数。B = 1、N ≥ 128 时，各方式取各自最优段长，`serial`、`schur`、`schur_cr` 的时间中位数分别是 `scan` 的 1.8、2.0 和 1.5 倍；两种 Schur 实现在数学上与值函数形式等价，但降阶系统的块大小为 2n，计算量更大。

最优段长随状态维和批量增大。B = 1 时，四旋翼与 srbd 的最优段长为 1，go2_inv 为 1 至 2，go2 为 2 至 4，h1 为 4 至 8；B 增大后最优段长随之增大，直到 L = N。原因是段内递推的计算量与 L 成正比、可并行的段数为 N/L，而跨段合并的元素运算每次约为 Riccati 一步的数倍：批量小时 GPU 空闲，应多分段以增加并行度；批量足以占满 GPU 时，并行带来的额外运算不再划算，串行递推最优。n 越大，元素运算相对 Riccati 越贵，最优段长越大。

与两个端点相比，中间段长在过渡区最有优势。h1 在 B = 1 至 16、N ≥ 128 时，最优中间段长比 L = 1 快 1.6 至 2.4 倍（中位数）；go2 与 go2_inv 在 B = 16 至 64 时比 L = 1 快 1.1 至 1.25 倍；四旋翼与 srbd 在 B = 256、N ≥ 128 时，最优中间段长比 L = 1 和 L = N 都快约 1.1 至 1.2 倍。在其余区域，最优段长等于或接近某个端点。

与 mpx 相比，批量小、时域长时分段求解器明显更快。B = 1、N = 512 时，加速比为：go2_inv FP64 1.22（L = 4），go2 FP32 1.21（L = 2），h1 FP64 1.35（L = 4），h1 FP32 5.0（L = 8，mpx scan 在此未通过精度校验，比较对象为 mpx 串行）。四旋翼与 srbd 在 B = 1、N = 512 时的加速比在 FP64 下为 15 至 18、FP32 下为 4.9 至 15，但其中最优配置是 L = 1，即纯并行扫描，比 mpx scan 快的主要原因是 mpx scan 在小状态维、批量为 1 时有一个 XLA 融合 kernel 耗时异常，而不是分段本身。B = 4、N ≥ 128 时，go2 与 go2_inv 的加速比为 1.2 至 1.3；B = 16 时两者在 FP32 下为 1.2 至 1.3，在 FP64 下为 1.05 至 1.09。h1 在 B = 4、N = 128 至 512 时的加速比在 FP32 下为 1.7 至 3.6，在 FP64 下为 1.0 至 1.35。

批量大时最优配置为 L = N，它与 mpx 串行是同一算法，耗时之比（L = N 除以 mpx 串行）在 go2_inv 与 h1 上为 0.91 至 1.03。go2 在 FP32 下为 0.94 至 1.03；在 FP64 下，B = 64 与 256 时各时域都慢 11% 至 12%，其余批量为 0.94 至 1.03，这一差别的原因尚未查明。四旋翼与 srbd（n = 12、13）在 B ≤ 256 时慢 10% 以内（个别配置 15%），B ≥ 1024 时慢 10% 至 22%，原因同样尚未查明，推测是小矩阵上每步多出的固定开销（对称化与数组拼接）。中等批量（B = 64）时，加速比在 go2_inv、go2、h1 上为 0.89 至 1.06，在四旋翼与 srbd 上为 0.97 至 1.57。

`segments.png` 上半部分为各负载、各精度在 N×B 平面上的加速比及对应的最优段长，下半部分为几个代表性配置下各方式的时间随段长的变化。

## 运行

本文的校验与计时均在 Lab010 服务器（单卡 RTX 4090）上运行，负载数据在该服务器的 NFS 盘 `/ext_workspace`，命令从仓库根目录执行。

```bash
# 在参考题上校验（每种精度单独运行）
PYTHONPATH=data/upstream/jax_ocp_solvers .venv/bin/python scripts/check_segmented.py \
  /ext_workspace/lichenxi/batch-or-time-mpc/workloads/go2/N128 --dtype float32 --lengths 1 4 16 128 \
  --report runs/segmented/check.json

# 分段长度扫描（全部负载，约 12 小时）
tmux new-session -d -s seg-grid \
  "WORKLOADS=/ext_workspace/lichenxi/batch-or-time-mpc/workloads RUN=$PWD/runs/segment-grid scripts/run_segment_grid.sh"

# 汇总；--replace 用另一轮测量中的 L = N 计时替换主扫描中的对应项
.venv/bin/python scripts/summarize_segments.py runs/segment-grid/grid --replace runs/segment-grid-LN/grid \
  --output results/segment-grid
```

汇总输出 `segments.csv`（全部计时与校验）、`best.txt`（每个 N、B 下各方式的最优段长、mpx 时间与加速比）、`accuracy.txt`（未通过校验的配置）、`drift.txt`（两轮测量的 mpx 串行耗时对比）和 `segments.png`。Lab010 上仓库中的 `runs/` 是指向 NFS 盘 `/ext_workspace/lichenxi/batch-or-time-mpc/runs` 的软链接，校验与扫描的状态文件、日志和逐配置的原始计时报告都保存在那里。
