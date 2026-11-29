# 负载集与 mpx 基线网格：成员 B 范围内的已有工作

按项目成员分工，LQ 测试负载的扩展和 mpx 两个求解器的全网格计时属于成员 B。成员 A 使用的 AI 编程助手在开始工作时没有读取最终的分工文档（项目成员分工.md），而是按开题报告中的旧分工（报告把负载与基线列在成员 A 名下）执行，因此先完成了这一部分。成员 B 若需要，可以直接使用或对照；若已有自己的实现，可以不采用。成员 A 的分段求解器在正确性校验和分段长度扫描中用到了其中的负载集和参考解，除此之外两者互不依赖。

以下导出与计时都在 Lab010 服务器（单卡 RTX 4090）上运行，负载数据和运行过程文件保存在该服务器的 NFS 盘 `/ext_workspace` 上，仓库中只有代码、文档和汇总结果。

| 内容 | 位置 | 说明 |
|---|---|---|
| LQ 负载集 | Lab010 NFS 盘 `/ext_workspace/lichenxi/batch-or-time-mpc/workloads`（约 11 GB） | 四旋翼、srbd、go2_inv、go2、h1 五种负载，n = 12、13、37、61、75；时域 N = 16、25、32、64、128、256、512；每个（机器人，N）256 道严格凸的 LQ 子问题（go2_inv 在 N = 512 为 192 道），FP32 保存 |
| 参考解与条件数 | 每个负载目录下的 `reference.npz`、`stats.json` | 每个（机器人，N）32 道题的 FP64 稀疏 KKT 参考解与 KKT 条件数估计 |
| mpx 基线网格结果 | `results/workload-grid/` | mpx 串行与 mpx scan 在 RTX 4090 上、B = 1 至 4096、两种精度下的计时、精度校验和显存不足边界，含相图 |
| 脚本 | `scripts/export_workloads.py`、`workload_stats.py`、`benchmark_grid.py`、`summarize_grid.py`、`run_workload_grid.sh` | 导出、统计、计时、汇总和一键运行 |
| 运行过程文件 | Lab010 NFS 盘 `/ext_workspace/lichenxi/batch-or-time-mpc/runs/workload-grid` | 导出与计时的状态文件、日志和逐配置的原始计时报告 |
| 上游源码快照 | Lab010 NFS 盘 `/ext_workspace/lichenxi/batch-or-time-mpc/upstream` | 导出负载所用的 mpx 完整源码（提交 76ac402，求解器子模块提交 2b7cbac）与 OSQP 四旋翼示例，对应仓库中的 `data/upstream` |
| 早期 Go2 预实验数据 | Lab010 NFS 盘 `/ext_workspace/lichenxi/batch-or-time-mpc/pilot` | `docs/go2-pilot.md` 所述预实验导出的 LQ 子问题，可由仓库脚本重新生成 |
| 说明 | `docs/workloads.md` | 生成方式、go2_inv 的等式约束消元、凸性筛选、网格设计和已知现象 |

校验判据（与 FP64 参考解的相对误差不超过 1%）实现在 `lq.verify` 中，是负载集、mpx 网格和分段求解器共用的。

成员 B 范围内的其余工作没有做：SOCU 与 HPIPM 两个外部基线尚未接入，A100 上的测量也没有进行。`benchmark_grid.py` 中的求解器由一个字典给出，外部基线只要封装成同样的接口（输入带批量维的 `LQProblem`，输出状态与控制轨迹）即可加入同一网格。
