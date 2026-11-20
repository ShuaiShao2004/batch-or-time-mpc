# 开发与实验约定

## 仓库布局

| 路径 | 用途 |
| --- | --- |
| `src/batch_or_time_mpc/` | 可导入的 Python 代码，包括求解、数据读取、计时与配置选择 |
| `scripts/` | 数据导出、运行实验和画图的命令入口 |
| `configs/` | 提交到 Git 的实验参数与数据来源清单 |
| `tests/` | 小规模正确性测试及其小型输入样例 |
| `docs/` | 开发说明和可复现的结果摘要 |
| `data/`、`runs/` | 各机器上的生成数据和原始实验输出，由 `.gitignore` 排除 |

以上是约定目录。随实际文件增加源码、测试和配置目录。

## 协作与环境

- `main` 用于整合已检查的改动。数据导出、求解器、计时与选择器分别用短分支推进，例如 `feat/go2-export`、`feat/riccati-scan` 和 `feat/benchmark`。
- 三人的第一个共同接口是一条可保存和重放的 LQ 子问题。数据组提供输入与来源，求解器组提供完整状态及控制解，测量组用同一输入记录结果。
- 项目环境优先用 `uv`。首次依赖配置应提交 `pyproject.toml` 和实际生成的 `uv.lock`。以 mpx 和 JAX 的小样例在 4090 上能同时跑通为环境验收。记录 mpx 和其求解器子模块的提交，CUDA 与 Python 兼容性以实跑为准。
- 公开代码的适配单独存放，记录上游来源和版本。新增复杂依赖前先用最小输入验证其接口和正确性。

## 数据与正确性

- 先用 OSQP 的四旋翼动力学和二次成本验证数学实现。这个等式 LQ 小题的所有求解路径使用同样的约束。
- Go2 首版候选为 mpx 前向动力学配置。保存数据时记录机器人配置、轨迹、随机种子、时域、精度和上游提交。导出内容应足以独立重放，包括阶段动力学、成本、初末条件及求解所用的正则化。
- 每个求解器统一比较相同的输入和输出。验算用 CPU FP64 稠密 KKT 小题，核对状态和控制序列、目标值与约束残差。记录实际精度和失败状态。

## 性能与选择器

- 主对照为 mpx 串行 Riccati、mpx 纯 scan 和本项目分段方法。cuPIQP Multistage 和 HPIPM 作为外部对照，先验证同一问题的解，再纳入计时。若测试 socu，记录矩阵转换和解恢复的成本。
- 每次在一张 GPU 上计时。预热和编译在重复计时前完成，每次等待计算结束。独立记录求解、输入转换与传输开销，跨实现的速度比较使用相同计时范围与精度门槛。
- 每次实验保留配置、代码版本、输入来源、GPU 型号与显存、驱动、Python/JAX 版本、数据精度、预热与重复次数。原始时间、显存与失败状态保存在对应的运行目录。
- 选择器和单阈值、固定段长及离线测速表比较。开发配置和留出配置事先确定，数据按轨迹留出。用实测最快的合法配置计算选择损失，跨卡时独立重测微基准，再对照完整求解结果。

## 参考

- [Python Packaging User Guide｜src 布局](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/)
- [uv｜依赖锁定和同步](https://docs.astral.sh/uv/concepts/projects/sync/)
- [JAX｜计时](https://docs.jax.dev/en/latest/benchmarking.html) · [显存分配](https://docs.jax.dev/en/latest/gpu_memory_allocation.html)
- [mpx](https://github.com/iit-DLSLab/mpx) · [OSQP 四旋翼示例](https://osqp.org/docs/examples/mpc.html)
