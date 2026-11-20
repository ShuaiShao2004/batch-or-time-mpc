# Go2 固定时域预实验

这组实验测批量变化对两条 mpx 基线的影响。Go2 保持 25 个规划步、61 维状态和 12 维控制。完整参数保存在 [go2-pilot.toml](../configs/go2-pilot.toml)。

## 输入与对照

- 使用站立、直走、向左转和向右转四种速度命令。每种命令从两个小幅扰动的初始关节姿态各运行一条短轨迹。每条轨迹 64 个物理步，每 4 步生成一次 MPC 输入。
- 同一个种子的四条轨迹组成一组，每组应有 64 个子问题。组内按场景交替取题，批量越大就在相同清单的前缀上继续加题。同一输入在一个批量内只出现一次。两组来自不同的轨迹，轨迹内的相邻样本仍有关联。
- FP32 与 FP64 重放同样的输入。每组都用 CPU FP64 稠密 KKT 参考解核对状态、控制、目标值与动力学残差。只给每条题均通过验算的方法计时。

## 计时

- 每个配置先编译、验算，再让每种可计时的方法预热 5 次。正式做 3 轮，每轮 20 次。每次随机决定方法的执行顺序，并等待 GPU 完成后读表。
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

某配置未过精度门槛时，测速脚本先保存该配置的误差再返回状态 1。保留对应 JSON 用于汇总。
