# Go2 固定时域预实验

这组实验测批量变化对两条 mpx 基线的影响。Go2 保持 25 个规划步、61 维状态和 12 维控制。完整参数保存在 [go2-pilot.toml](../configs/go2-pilot.toml)。

## 输入与对照

- 使用站立、直走、向左转和向右转四种速度命令。每种命令从两个小幅扰动的初始关节姿态各运行一条短轨迹。每条轨迹 64 个物理步，每 4 步生成一次 MPC 输入。
- 同一个种子的四条轨迹组成一组，每组应有 64 个子问题。组内按场景交替取题，批量越大就在相同清单的前缀上继续加题。同一输入在一个批量内只出现一次。两组来自不同的轨迹，轨迹内的相邻样本仍有关联。
- FP32 与 FP64 重放同样的输入。校验判据见[第一轮求解验证](lq-smoke.md)。所有方法都计时，汇总时只采用每条题均通过校验的配置。

## 计时

- 每个配置先编译、校验，再让每种方法预热 5 次。正式做 3 轮，每轮 20 次。每次随机决定方法的执行顺序，并等待 GPU 完成后读表。
- JSON 保留输入编号、每条题的误差、方法顺序和全部计时。汇总报告记录中位数、四分位距和 p95。编译或缓存载入时间、一次输入传输时间以及编译器估算显存分别保留。
- 这是前期预实验。比较只覆盖固定时域、单张 GPU 和这两组短轨迹。

## 复现

从仓库根目录运行。GPU 编号按空闲卡调整。

```bash
"$HOME/.local/bin/uv" sync --locked --python 3.11 --extra cuda --extra sim --extra plots
.venv/bin/python scripts/fetch_sources.py
mkdir -p data runs
out=$(mktemp -d "$PWD/runs/go2-pilot.XXXXXX")
input=$(mktemp -d "$PWD/data/go2-pilot.XXXXXX")/samples
export CUDA_VISIBLE_DEVICES=2
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1
PYTHONPATH="$PWD/data/upstream/mpx-source" .venv/bin/python \
  scripts/export_go2.py "$input" --plan configs/go2-pilot.toml
export PYTHONPATH="$PWD/data/upstream/jax_ocp_solvers"
.venv/bin/python scripts/benchmark_lq.py "$input" \
  --plan configs/go2-pilot.toml --dtype float64 --report "$out/fp64.json"
.venv/bin/python scripts/benchmark_lq.py "$input" \
  --plan configs/go2-pilot.toml --dtype float32 --report "$out/fp32.json"
.venv/bin/python scripts/summarize_pilot.py "$out/fp64.json" "$out/fp32.json" --output "$out"
```

某配置未通过校验时，测速脚本照常计时并保存结果，最后返回状态 1。保留对应 JSON 用于汇总。

## 精度

所有配置的解都在 1% 门槛以内。FP64 下两条路径的状态与控制相对误差都不超过 1e-7。FP32 下串行的相对误差不超过 1.2e-5，scan 为 1e-4 到 5.4e-4，比串行高一到两个数量级，最大值随批量增大而略有上升，因为较大的批量包含更多题目；同一道题的误差与批量无关。

## mpx scan 的耗时构成

mpx 的 scan（`tvlqr_gpu`）在合并步骤中对 61×61 矩阵做两次显式求逆（`jnp.linalg.inv`），在 GPU 上对应 cuBLAS 的批量 LU 分解与三角求解。把这两次求逆替换为恒等映射后（解不再正确，仅用于计时归因），seed 11 输入在 FP64 下的反向递推耗时如下，单位为 ms：

| B | mpx scan | 去掉求逆 | 求逆占比 | mpx 串行 |
|---|---|---|---|---|
| 1 | 6.96 | 1.62 | 77% | 4.82 |
| 4 | 7.94 | 2.33 | 71% | 3.76 |
| 16 | 12.95 | 4.84 | 63% | 3.88 |
| 64 | 35.31 | 16.15 | 54% | 5.89 |

求逆占 scan 反向耗时的 54%–77%。去掉求逆后 B=1 只需 1.6 ms，低于串行的 4.8 ms，因此小批量时 scan 慢于串行主要来自合并步骤的实现方式，而不是 25 步时域下时间并行本身。去掉求逆的耗时只是下限，正确的实现仍需要线性求解。即使去掉求逆，scan 在 B=64 时仍需 16 ms，而串行基本不随批量变化。本项目实现 scan 时，合并步骤不做显式求逆，改为分解后直接求解。mpx 的两条路径作为外部对照保持原样。
