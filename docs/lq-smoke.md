# 第一轮求解验证

- 四旋翼使用 OSQP 示例的动力学、初值和二次代价。两条求解路径统一采用等式 LQ，生成数据标记为基于公开模型构造。
- Go2 使用 mpx 前向动力学和 MuJoCo 无窗口仿真。去掉无碰撞、且所属刚体有显式惯量的渲染网格。保存求解器实际收到的正则化输入。每条样本记录采集步数、命令和来源提交。
- 数据使用 NPZ，每条样本包含 Q、q、R、r、M、A、B、c。状态和控制的交叉项为 xᵀMu，c 首项为初始状态，其余为动力学仿射偏移。批量拼接会新增最前面的批量轴。
- 复用 mpx 子模块的 Riccati 与 scan，统一返回状态与控制。用 CPU FP64 稠密 KKT 校验小样本。记录精度、原始计时与误差。
- 本轮首要范围为单卡 4090 的冒烟验证。固定 Go2 时域和少量样本用于检查流程。

## 在 server010 上运行

以下命令从仓库根目录执行。按当前空闲情况选一张 GPU。示例使用 GPU 2。

```bash
"$HOME/.local/bin/uv" sync --locked --python 3.11 --extra cuda --extra sim
.venv/bin/python scripts/fetch_sources.py
.venv/bin/python scripts/build_quadcopter.py \
  data/upstream/osqp-mpc-v1.0.0.rst data/quadcopter/osqp-n10.npz

export CUDA_VISIBLE_DEVICES=2
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1

mkdir -p runs
out=$(mktemp -d "$PWD/runs/lq-smoke.XXXXXX")
go2=$(mktemp -d "$PWD/data/go2.XXXXXX")/samples

PYTHONPATH="$PWD/data/upstream/mpx-source" .venv/bin/python \
  scripts/export_go2.py "$go2" --steps 9 --forward-speed 0.2

export PYTHONPATH="$PWD/data/upstream/jax_ocp_solvers"
.venv/bin/python scripts/benchmark_lq.py \
  data/quadcopter/osqp-n10.npz --report "$out/quadcopter.json"
.venv/bin/python scripts/benchmark_lq.py \
  "$go2"/*.npz --report "$out/go2.json"
```

- 下载脚本取 OSQP v1.0.0 示例、固定提交的 mpx Go2 模型和匹配的求解器子模块。Go2 仿真输入由本项目运行后导出。
- 导出的数组是 MPC 内部一步优化的输入。每个文件保留来源、正则化后的矩阵、仿真步和速度命令。
- 计时覆盖 Riccati 反向求解及前向恢复状态和控制。编译与输入传输单独记录。JSON 包含每次计时、误差及中位数。
- 每个解与 CPU FP64 稠密 KKT 参考解比较。状态和控制轨迹分别计算相对误差 ‖x − x\*‖∞ / ‖x\*‖∞，两者都不超过 1% 且没有非有限值时判为通过。这一门槛对 FP32 和 FP64 相同，只用于排除算错的解；可用解之间的精度差异通过记录的相对误差（状态、控制、目标值）和动力学残差报告。按机器精度设定的门槛在这里不适用：Go2 题的 KKT 条件数约为 1e12，FP32 下前向误差的理论上界超过 1；在 FP64 下，标准 Riccati 递推的解在缩放后的 KKT 后向误差检验中也达不到 LAPACK 测试的容差。
- 所有求解器都计时。报告逐题保留相对误差与通过状态，汇总和速度比较只采用通过校验的配置。若一个或多个求解器未通过，脚本写完报告后返回非零状态。
- 这组短轨迹验证数据导出与求解流程。跨批量、时域和显卡的速度结论需要单独扫实验配置。
