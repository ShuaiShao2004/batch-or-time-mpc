# LQ 负载集与 mpx 基线网格

负载集覆盖五档状态维和七档时域，用于测量相图和标定代价模型。参数见 [workloads.toml](../configs/workloads.toml)。

| 负载 | 来源 | n | m | 说明 |
|---|---|---|---|---|
| quadrotor | OSQP 四旋翼示例 | 12 | 4 | 线性时不变模型，每个时域只有一道题 |
| srbd | mpx `config_srbd`（Aliengo 单刚体模型） | 13 | 12 | |
| go2_inv | mpx `config_go2_inv`（Go2 逆动力学形式） | 37 | 24 | 原问题每步带 18 个等式约束，消元后得到 |
| go2 | mpx `config_go2`（Go2 全身前向动力学） | 61 | 12 | 与 [Go2 预实验](go2-pilot.md) 同一配置 |
| h1 | mpx `config_h1`（Unitree H1 全身） | 75 | 19 | |

## 生成方式

每个 mpx 配置在导入时把时域 N 替换为 16、25、32、64、128、256 或 512，步长保持 0.02 s，因此长时域对应更长的规划时间（N=512 为 10.24 s）。控制器在 MuJoCo 中按站立、直走、左转、右转四种速度命令运行，每种命令从 4 个小幅扰动的初始关节姿态各运行一条轨迹，每条轨迹记录前 16 次 MPC 调用中求解的 LQ 子问题，每个（机器人，N）共 256 道题。各机器人的仿真频率、底层力矩接口和接触估计沿用 mpx 对应示例。导出时控制器使用串行 Riccati 路径（`limited_memory=True`），记录的是求解器实际收到的、已含正则化的输入。数组按 FP32 保存，与 mpx 的运行精度一致。

go2_inv 求解的是带等式约束 h_x x + h_u u + h = 0 的 LQ 问题。h_u 行满秩时，令 u = F x + f + Z w，其中 F = −h_u⁺h_x、f = −h_u⁺h，Z 的列张成 h_u 的零空间，问题即化为状态 37 维、控制 24 维的无约束 LQ 问题。导出时对每个时域的前两道题核对：消元后问题的解映射回原变量，与原约束问题的稠密 KKT 解及 mpx 自身的约束 Riccati 解一致（相对差约 1e-13），原约束问题的输入另存为 `constrained-source-*.npz`。

所有负载只保留严格凸的子问题，即 Riccati 反向递推中每一步的 G = R + BᵀPB 都正定（用 FP64 Cholesky 分解判定），这与该 LQ 问题对控制量严格凸等价。这是本项目各求解器的共同前提：串行 Riccati 依赖 Cholesky 分解，在不满足时会得到非有限值，而以 LU 分解为基础的 scan 仍会给出 KKT 驻点。四旋翼、srbd、go2、h1 导出的子问题全部满足这一条件。go2_inv 消元后的子问题有相当一部分不满足，满足的比例在 N=16、25 时为 100%，N=32 时约 53%，N=64 与 N=128 时约 78%，N=256 时约 10%，N=512 时约 6%；因此 go2_inv 按种子 1000、1001、… 继续仿真更多轨迹，直到保留 256 道题或达到 400 条轨迹。N=512 在 400 条轨迹内只得到 192 道严格凸的题，其余时域均为 256 道。N=32 至 128 时被剔除的题以直行命令下的居多；N=256 与 512 时四种命令被剔除的数目相近，而站立命令下的题更常满足条件，保留的题中站立命令占多数（N=512 的 192 道中有 105 道）。保留的 go2_inv 题目在命令上的分布因此并不均衡，每条轨迹保留与剔除的数目记录在 `trajectories.json`。

每个负载目录另有 `stats.json` 与 `reference.npz`。后者是从 256 道题中等间隔选出的 32 道题的 FP64 参考解，由稀疏 LU 分解加一步迭代精化求得，同时给出 KKT 矩阵 1-范数条件数的估计；`stats.json` 记录维数、题数和条件数分布。

## 基线网格

`scripts/benchmark_grid.py` 对每个（机器人，N，精度）测量 mpx 串行 Riccati 与 mpx scan 在 B ∈ {1, 4, 16, 64, 256, 1024, 4096} 下的完整求解时间（反向递推加正向恢复，不含输入传输与编译）。校验在参考子集上对每个求解器做一次，判据同 [第一轮求解验证](lq-smoke.md)；同一道题的误差与所在批次无关，因此不随 B 重复校验。B 超过 256 时批量内的题目按顺序重复。每个批量先编译、预热 3 次，再按随机交替的顺序计时，至少 5 次、至多 30 次，单个批量的计时预算为 10 s。输入超过 GPU 显存的 80% 时记为 `input_exceeds_memory`；编译或执行时显存不足记为 `oom`，此后该求解器的更大批量记为 `skipped_after_oom`。

小规模问题上 mpx scan 在 B=1 时的耗时可能远高于 B=4，例如 srbd 在 N=64、FP32 下 B=1 为 90 ms、B=4 为 3 ms。这来自 XLA 对 mpx scan 正向恢复部分的融合：在批量为 1 时，大量计算被融合进一个只输出 (N+1)×n 状态轨迹的 kernel，可用的并行线程很少；不加批量维、直接对单道题编译时同样出现。这一现象在 n=12、13 的负载上明显，在 go2、h1 上未出现，属于 mpx 实现经 XLA 编译后的性质，网格中如实记录。

h1 的 KKT 矩阵 1-范数条件数约为 1e13。FP32 下 mpx scan 在 N=32 至 512 的参考子集中有 3 至 13 道题（共 32 道）相对误差超过 1%，最大约 6%；mpx scan 在合并步骤中显式求逆，舍入误差随条件数放大。同一负载上的 FP64 scan 与两种精度下的串行 Riccati 全部通过校验。相图中 h1 FP32 的 scan 计时对应的是未通过精度校验的求解器，比较时需要注意。

汇总脚本输出 `grid.csv`（全部计时与校验结果）、`winners.txt`（各配置下串行时间与 scan 时间之比）和 `phase-diagram.png`（各负载、各精度的 N×B 相图）。RTX 4090 上的结果保存在 `results/workload-grid/`，其中 `reports/` 为各（机器人，N，精度）的原始计时报告。

## 运行

以下结果均在 Lab010 服务器（单卡 RTX 4090）上运行，命令从仓库根目录执行。mpx 完整源码位于 `data/upstream/mpx-full`（固定提交 76ac402，求解器子模块 jax_ocp_solvers 为提交 2b7cbac）；`fetch_sources.py` 只下载其中 Go2 所需的部分，完整源码需按这两个提交号取得，Lab010 上 `data/upstream` 的副本保存在 NFS 盘 `/ext_workspace/lichenxi/batch-or-time-mpc/upstream`。负载数据约 11 GB，放在该服务器的 NFS 盘 `/ext_workspace`。

```bash
tmux new-session -d -s bot-grid \
  "WORKLOADS=/ext_workspace/lichenxi/batch-or-time-mpc/workloads RUN=$PWD/runs/workload-grid scripts/run_workload_grid.sh"
```

进度追加在 `runs/workload-grid/status.txt`，各步骤日志在 `runs/workload-grid/logs/`，结束后汇总写入 `runs/workload-grid/summary/`。脚本可以中断后重新执行，已完成的导出（目录内有 `.complete`）和已完成的计时报告会被跳过。停止运行用 `tmux kill-session -t bot-grid`。Lab010 上仓库中的 `runs/` 是指向 NFS 盘 `/ext_workspace/lichenxi/batch-or-time-mpc/runs` 的软链接，各次运行的状态文件、日志和逐配置的原始计时报告都保存在那里。
