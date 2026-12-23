# 四机携网实验与归档恢复

## 当前工作区

此目录仅跟踪本说明。下表为本机数据，克隆仓库不会下载这些批次。旧版已提交的结果可通过 `git ls-tree -r --name-only ef62bea -- quality_reports` 查询；新实验需另行备份。

| 研究内容 | 保留目录 |
|---|---|
| 四机 INDI 与开阔场地 | `26-12-22-net_indi_transport/`、`26-12-23-net_open_transport/` |
| 三机 MARTS 复现 | `26-12-22-marts_reproduction/` |
| 方块、泛化与适应性对照 | `26-12-21-net_capture_light_physics/`、`26-12-22-net_capture_cube/`、`26-12-22-net_generalization/`、`26-12-22-stage5_stability/`、`26-12-22-net_adaptive_capture/` |
| 原生录像构图与叠字参考 | [12 月 10 日样片](26-12-10-net_suspended_ball_generalization/video/)；完整批次另存于外部归档 |

本地结果不是完整 Git 快照。四机运输启动读取 `cfg/net/bounded-course.json`，不再读取实验目录。捕捉对照仍需原权重，例如 `26-12-22-net_capture_cube/basic-bounded/786432.pt` 和 `26-12-22-net_generalization/best.pt`。不在历史批次上重跑或覆盖结果。

## 2026-12-23 归档

- 代码：本地 Git 标签 `archive/before-cleanup-20261223` → `d72f5c2`。保留了静态门与夹具、早期 NetCapture、门阵机动、森林、单绳悬球、旧图表及 MADDPG、MAPPO Mask、MAT、PSRO 扩展。该标签是整理前代码，不是每批实验各自的原始版本。
- 数据：同级目录 `../OmniDrones-Archive/2026-12-23/`（相对仓库根）。`quality_reports/` 保存 12 月 2–10 日和 18 日的历史批次；`scripts/{wandb,outputs,results_video}`、`outputs/` 保存更早的权重、日志、USD 和视频。原有实验汇总和技术笔记在 `docs/`。这是同盘归档，不是异地备份。
- 迁移：环境初始化、录像校验和统计见 `research/common/`；原 `NetGate` 的通用装配与重置见 `omni_drones/envs/transport/net_base.py`，轨迹见 `omni_drones/planning/net_trajectory.py`。旧文档中的路径和行号以标签为准。

## 恢复一个旧实验（不覆盖当前目录）

在仓库根目录运行。示例只提取代码及指定批次，不会创建分支，也不需要切换当前工作树。

```bash
set -eo pipefail
archive="$PWD/../OmniDrones-Archive/2026-12-23"
legacy=$(mktemp -d "$PWD/../OmniDrones-Legacy.XXXXXXXX")
git archive archive/before-cleanup-20261223 -- cfg scripts omni_drones setup.py README.md | tar -xf - -C "$legacy"
mkdir -p "$legacy/quality_reports"
cp -a "$archive/quality_reports/26-12-07-net_forest" "$legacy/quality_reports/"
cp -a "$archive/legacy-inputs/." "$legacy/"
echo "$legacy"
```

按需再复制相关批次、`scripts/wandb/` 或其他资产。检查脚本中的绝对路径与输出目录，避免写回归档。需在新目录优先设置 `PYTHONPATH`，不要混用当前包。要查看单个文件可用 `git show archive/before-cleanup-20261223:scripts/eval_net_forest.py`。
