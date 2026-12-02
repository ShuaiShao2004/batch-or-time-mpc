# Batch or Time? · MPC Solver Benchmark

并行算法课程项目。给定机器人 MPC 子问题的批量、规划步数、数值精度和 GPU，比较批量串行 Riccati、时间并行 scan 和分段求解，并检验能否提前选出接近实测最快的配置。

## 当前里程碑

在 `server010` 的单张 RTX 4090 上，用一个四旋翼 LQ 小题和一条 Go2 仿真导出的 LQ 子问题，核对串行 Riccati 和纯 scan 的答案。然后给出同一输入的首张计时表。

完成 4090 的求解器、基线与选择器实验后，在 `server007` 的单张 A100 上复用同一批输入和代码，重新测硬件微基准并检验选择结果。

- [Go2 固定时域预实验](docs/go2-pilot.md)
- [第一轮数据生成与计时命令](docs/lq-smoke.md)
- [开发与实验约定](docs/development.md)
- [C 部分代价模型、策略选择与留出评估](docs/selector-experiments.md)
- [成员 C 完整工作总结和 5090 最终结果](docs/member-c-project-report.md)
- [仓库内开发指引](AGENTS.md)
