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

## 成员 A 的分段求解器

`solvers.py` 通过 `seg_(serial|scan|schur|schur_cr)_L<length>` 解析名称，按单题接口接入统一计时和校验。实际段长取 min(L, N)。在当前 N ≤ 512 的分段网格里，`seg_scan_L512` 是单段串行 Riccati 端点。

`configs/grid-segmented-{4090,a100}.toml` 使用本分支的 Go2、H1 和 SRBD 题库，每格 6 个进程。`configs/grid-segmented-apools-{4090,a100}.toml` 使用 `scripts/import_member_a_pools.py` 导入的 `a_*` 题库，每格 4 个进程，覆盖 Go2、H1 的 N = 256、512 和 Go2 逆动力学的 N = 25、128、512。导入脚本将 `go2_inv` 写成 `a_go2inv`，将轨迹 ID 作为场景 ID。两组配置均计时 `mpx_serial`、`mpx_scan`、`serial_unroll4`，以及小于 N 的 `seg_scan_L{1,2,4,8,16,32}` 和 `seg_scan_L512`，单任务时限为 5400 秒。硬件迁移、统计协议与超时变更见 [预注册偏离 7–13](preregistration.md#偏离记录)。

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

## 离线分析

- `analyze_segmented.py` 汇总合法段长、延迟和基线对比。`analyze_h2h3.py` 使用本分支题库检验 H2/H3，并可读入同 GPU 的 `h1.json` 做 Holm 校正。导入题库只用于探索性分析。
- `gpu_hours.py RUN ... [--out CSV]` 从 `events.jsonl` 汇总已结束的尝试，重试和超时均计入总时长。退出码为 0 且标为有效的尝试单独计时。缺日志的运行显示 `n/a`，CSV 默认写入 `analysis-out/`。
- `compare_bstar.py SERVER010_ANALYSIS MERGED_ANALYSIS [--out CSV]` 比较主比较速度版 B\* 的区间及重叠情况，并报告合并区间几何中点除以 server010 区间几何中点。仅两侧均为正且有限的区间计算比值，CSV 默认写入 `analysis-out/`。`analyze_grid.py` 接受多个运行目录，常规加密用独立的块编号。同块同进程序号会覆盖计时样本，合并桥接复测时先在独立输出目录中给复测报告分配不冲突的进程序号。
- `scripts/regenerate.sh DATA_ROOT [OUT_ROOT [SEGMENTED_DATA_ROOT]]` 用保存的报告重建 4090/A100 网格及图、精度、闭环、分段、H2/H3 和台账，缺数据的步骤会打印跳过原因。默认输出到当前目录下的 `analysis-out/`，可用 `PYTHON` 指定解释器。
