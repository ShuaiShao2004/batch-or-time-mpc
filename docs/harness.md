# 计时框架与求解器接口

本文说明成员 B 维护的统一计时框架：求解器怎样接入，一个计时进程做什么，输出里有什么。计划和判定规则见 [B 的工作计划](benchmark-plan.md)。

## 求解器接口

- 求解器写成**单题**函数 `solve(problem: LQProblem) -> (X, U)`。X 的形状是 (N+1, n)，U 是 (N, m)，精度跟随输入。
- 在 `src/batch_or_time_mpc/solvers.py` 里用 `@register("名称")` 注册一个工厂函数，工厂返回 `solve`。框架统一套上 `jax.jit(jax.vmap(solve))`，所以不要在 `solve` 里再 jit 或 vmap 批量维。
- LQ 约定：x₀ = c₀，x_{t+1} = A_t x_t + B_t u_t + c_{t+1}，代价 ½xᵀQx + ½uᵀRu + xᵀMu + qᵀx + rᵀu。输入的 Q、R 已经对称化。
- 名称后面可以加 `@nocmdbuf`，表示编译时关闭 XLA 的 CUDA graph（command buffer）。这个开关按可执行文件生效，所以同一进程里可以把开、关两种交替计时。
- 新求解器接入前，先在小题上通过判据：`tests/` 里有 Go2、四旋翼和合成题三个小样例。

已注册的求解器：

| 名称 | 内容 |
|---|---|
| `mpx_serial` / `mpx_scan` | mpx 的串行 Riccati 与 associative scan，原样调用 |
| `serial_unroll4` | mpx 的单步函数，`lax.scan` 展开系数取 4 |
| `scan_solve` | mpx scan，合并步骤的两次显式求逆换成 LU 分解加三角求解 |
| `rlqr_serial` / `rlqr_scan` | `regularized_lqr_jax`（固定提交，对偶正则取 0） |
| `socu_dual` | 对偶 Schur 补转换后用 socu 求解，再恢复原变量；要求每段 Hessian 正定 |

## 一个计时进程

`scripts/run_block.py` 负责一个（题库, 精度, B 块）：

1. 记录环境：git 版本、上游提交、各库版本、相关环境变量、GPU 型号与 UUID、绑核掩码；开始和结束时各记一次主机负载、PSI 和本卡上的进程。
2. 启动 200 ms 一次的 nvidia-smi 遥测，写进同名 `.gpu.csv`。
3. GPU 预热 2 s 后测空操作底噪和 2048² 矩阵乘的金丝雀耗时；进程结束前再测一次。
4. 对每个 B（顺序随机）：
   - 题目由 `--tile-seed` 决定：题库按种子打乱后循环平铺，较大的 B 是较小 B 的前缀；
   - 每个求解器提前编译（不用持久缓存），对优化后的 HLO 求哈希，记录编译器显存分析；
   - 第一次运行的结果逐题对照 CPU 参考解，按判据打"通过 / 不通过"，不通过的照样计时；
   - GPU 预热 1 s，每个求解器预热 5 次；
   - 计 3 轮、每轮 20 次，每次重复都随机排列求解器顺序，计时循环里关掉垃圾回收。
5. 判定整个进程是否作废：本卡出现其他进程、金丝雀漂移超过 max(10%, 3×MAD)、出现过热降频，或者负载超过 `--max-load`。功率墙降频只记录不作废。

输出 JSON 记录：每次计时的原始样本、每次重复的顺序、每轮开始时间、编译时间、HLO 哈希、逐题误差、作废原因。

## 网格

`scripts/run_grid.py configs/<网格>.toml` 把网格拆成许多个上面的进程，全局随机排序后分给各 GPU。每张卡一个工作线程，开跑前等本卡空闲、负载低于上限，再绑到该卡所在 NUMA 节点的核上运行。作废的进程最多重跑 3 次，所有尝试都保留。显存放不下的格子由编译期显存分析（`scripts/memory_model.py`）事先列出，标为 `skipped_by_model`。

## 统计

`src/batch_or_time_mpc/stats.py`：

- 推断单位是进程。格子的耗时 = 各进程中位数的中位数，置信区间用两层 bootstrap（先抽进程，再抽重复）。
- 两种方法比较：每个进程里取同一次重复中两者耗时的对数比，进程取中位数，再对进程做 cluster bootstrap。
- 每格判为四类：赢、输、等价（TOST，90% 置信区间落在 ±log(1+SESOI) 内）、不确定。
- B\*：对数比曲线在 log₂B 上的变号点，线性插值；bootstrap 时每个 B 独立抽进程，不变号的抽样记为"截断"。
