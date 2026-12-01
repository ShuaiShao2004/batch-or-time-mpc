# 成员 C：代价模型、策略选择和留出评估

本分支以成员 B 已集成 A 的计时框架为基线。使用同一批 LQ 输入、同一精度、同一次进程内交错计时的数据比较各候选。旧版 5090 数据使用不同的验收和计时格式，保留为独立预实验。

## 交付物和口径

- 预测目标是数据已在设备上的热求解延迟。校准单次调用、Riccati 递推、scan 各层、分段摘要与段内恢复。编译和输入传输仍由 B 的计时框架单独记录。
- 候选包括 `mpx_serial`、`serial_unroll4`、`mpx_scan`、`scan_solve` 和 A 的 `seg_scan_L*`、`seg_serial_L*`。分段的有效长度是 `min(L,N)`，按向上取整的段数处理填充。独立阶段微基准只是近似，JAX/XLA 融合和内存行为需要用完整求解计时评估。
- 每种 `(GPU, n, m, dtype)` 使用独立微基准。开发格可用于拟合有限幅度的阶段权重，纯微基准预测同时保留。默认不给超出测量宽度的候选预测。`--extrapolate` 启用明确标记的线性外推，便于评估覆盖与误差。
- 选择器和固定串行、固定 scan、固定段长、单一批量阈值及开发集近邻表对比。用该格相同候选集合内实测最快的合法求解器作为 oracle。输出选择覆盖率、命中率、10% 容差命中、慢于 oracle 的比例，以及延迟预测误差。无数据、超显存、数值失败和未选出配置分别计数。
- 正确性使用 B 的 1% 逐维状态和控制误差门槛。按题库、精度和求解器汇总数值失败，按场景聚类，重复出现在多个批量的同一道题只计一次。C 的开发证据和留出得分各自在对应划分里聚类，避免把 B 全网格的留出信息交给拟合程序。可选 `--kkt-diagnostics` 记录反推乘子的残差，数值判定依据仍是 B 的轨迹门槛。
- 同一格各进程使用同一批题，对不同设备、主机或批次组成拒绝混合。外部基线、`@nocmdbuf` 和分段 Schur 变体当前没有 C 的阶段模型。计划会列出这些候选，验收用已建模且同进程实测的候选集合。

## 5090 功能验证

在新的检出目录运行即可。以下复用 5090 原项目的 Python 环境和固定版本的上游求解器。

```bash
export PYTHON=/home/gujiawei/batch-or-time-mpc/.venv/bin/python
export PYTHONPATH="$PWD/src:/home/gujiawei/batch-or-time-mpc/data/upstream/jax_ocp_solvers"
bash scripts/run_member_c_smoke.sh runs/member-c-smoke cpu
```

合成小网格为 4 状态、2 控制、奇数时域 5 和 7，含 FP32/FP64 和 8 个求解配置。脚本依次生成题库、校准、用 B 的框架计时并采集 KKT、提取开发格、封存预测，最后才提取留出格评分。结果在 `runs/member-c-smoke/{blocks,frozen,score}/`。用空闲 GPU 测功能时把最后一个参数改为 `gpu`，输出目录使用新名称。

仓库同时提供 Go2 N=25 和四旋翼 N=10 样例。可把每个 NPZ 放到单独目录，再用 `scripts/run_block.py --pool ... --platform cpu --dtype float32 --batches 1 --solvers mpx_serial serial_unroll4 mpx_scan scan_solve seg_scan_L4 seg_scan_L512 --kkt-diagnostics --out ...` 重放。对两种精度各跑一次。CPU 样例用来核对解和流程，正式选择模型需要目标 GPU 的微基准与计时。

## 与 B 交接

### 1. 题库所有者生成标签为空的计划，并交开发数据

在具有 B 题库、依赖和日志的仓库执行。`device` 应为 `jax.devices("gpu")[0].device_kind` 的实际值。旧版运行报告可用 `--root` 指到拥有原始题库的目录，用于恢复每个样本的场景标签。

```bash
export PYTHONPATH="$PWD/src:$PWD/data/upstream/jax_ocp_solvers"
device='NVIDIA GeForce RTX 4090'
r=runs/member-c-4090
python scripts/member_c.py plan --grid configs/grid-4090.toml --root "$PWD" \
  --platform gpu --device "$device" --heldout configs/heldout-4090.json --out "$r/plan.json"
python scripts/member_c.py extract --plan "$r/plan.json" --split dev \
  --reports runs/grid-4090 --out "$r/dev.json"
CUDA_VISIBLE_DEVICES=0 python scripts/member_c.py calibrate --plan "$r/plan.json" \
  --widths 1,2,4,8,16,32,64,128,256,512 --out "$r/microbench"
```

交给 C 的是 `plan.json`、`dev.json` 和 GPU 微基准 JSON。第一轮无需传题库 NPZ。A100 的计划用 `configs/grid-a100.toml` 和 `--all-heldout`，在 A100 上另跑校准，冻结时省略 `--development`。如有预先独立采集的 GPU 微基准，可复用同一目标设备和形状的 JSON。

### 2. C 冻结预测

```bash
r=runs/member-c-4090
python scripts/member_c.py freeze --plan "$r/plan.json" --development "$r/dev.json" \
  --microbench "$r"/microbench/*.json --out "$r/frozen"
```

先交 `predictions.json`、`predictions.sha256` 和可阅读的 `predictions.csv`。请 B 保存摘要或共同记录该 SHA256，再开始评分。对一个已知合法候选列表做单点选型时，可另外用 `scripts/member_c.py choose`，通过 `--pool`、`--dtype`、`--batch`、`--eligible` 指定问题；输出可直接交给 B 的求解器注册表。

### 3. B 打开留出格，只用同一设备同一计时口径的报告评分

```bash
python scripts/member_c.py extract --plan "$r/plan.json" --split heldout \
  --reports runs/grid-4090 --out "$r/heldout.json"
python scripts/member_c.py score --plan "$r/plan.json" --predictions "$r/frozen/predictions.json" \
  --heldout "$r/heldout.json" --out "$r/score" --plot
```

`summary.json`、`choices.csv` 和 `latency_errors.csv` 分别提供按精度汇总、逐格选型和模型误差。`--plot` 生成选择覆盖率和减速分布摘要图，依赖项目已有的 `plots` 扩展。任何代码、题库、协议或预测改动都使用新输出目录。

横向比较前，用脚本的 `audit-inputs --left 4090-heldout.json --right a100-heldout.json --out input-audit.json` 核对共同格子的批次指纹。题库同名仍可能因为不同 `tile_seed` 而得到不同的输入顺序。需要逐题、逐批配对时，仅使用相同指纹的格子或用统一种子补测。

### 分段联合评估

在现有日志上先做，分别用 B 的 `grid-4090.toml` 和 `grid-segmented-4090.toml` 创建计划。主网格和分段网格候选不完全重合，使用各自配对的日志和 oracle，避免用不同进程的结果拼出同一个比较。如需要把 `scan_solve` 和分段一起评估，可用 `configs/member-c-go2.toml`，它只测 Go2 N=25、64、128，批量 1、4、16、64，两种精度和四个进程。以 B 的同一份输入跑，按实际 CPU 亲和和空闲 GPU 替换以下参数。

```bash
python scripts/run_grid.py configs/member-c-go2.toml --dry-run
python scripts/run_grid.py configs/member-c-go2.toml --gpus 0 --cores 2-5
```

把这个配置用于 `member_c.py plan` 时，可继续使用 `configs/heldout-4090.json`，N=128 整档保持留出。未列入划分的新点默认留出。如果只想看特定设备或主机，先让 B 提供相应目录。用于估计正式交叉边界时仍用 B 已登记的加密流程，四档批量是选型集成试验。

## H4 的固定开销对照

`scripts/member_c_h4.py` 提供 C 所需的预测和复核入口。

1. 目标是同一主机和 N≤32 的题库，配对比较 `serial_unroll4` 与 `mpx_scan`。用独立 profiler 样本、另一次微基准或指定的敏感性假设，生成 CSV `pool,dtype,B,mode,solver,fixed_ms`。每格需要两种算法在 `jit` 和 `eager` 模式下各一条。记录估计来源，避免用最终测试延迟反推同一格的开销。
2. 先执行 `predict --plan ... --base-predictions ... --overheads ... --provenance ... --out ...` 并保存 SHA256。代码用已有模型的阶段计算项不变、替换各模式的固定开销，预测 B* 是否移动。阶段融合本身也可能变化，因此要报告这项近似。
3. 再执行 `measure --pool ... --dtype ... --batches ... --out ...`，在同一输入上测整段 JIT 和 JAX eager。`--trace-dir` 可对最后一档批量额外保存带标签的 profiler 跟踪，采集在计时循环之外。最后用 `score --plan ... --predictions ... --measurements ... --out ...` 比较共同有效网格上的交叉方向和幅度。未夹住交叉点时保留无定论。正式 H4 仍由 B 结合独立 GPU profiler、复测进程和预注册规则判定。

## 当前验证

5090 主机的 CPU 功能验证中，合成网格通过 224 次逐题校验，6 个留出格完成了选型和评分。Go2 和四旋翼样例各跑两种精度，6 个候选共通过 24 次对照。H4 在合成小题上完成两种执行模式的验算和计时，该小网格没有观测到交叉点。4090 和 A100 的逐格正式选型结果保留给数据所有者，用封存预测和现有报告评分。
