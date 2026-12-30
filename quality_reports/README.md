# 四机携网实验数据索引与归档说明

本目录仅由 Git 跟踪此说明文件，所有实验批次均为本机数据（克隆仓库不会下载这些批次）。完整研究演进与文档导航请见 [docs/net_transport/00_总览与技术路线.md](../docs/net_transport/00_总览与技术路线.md)。

## 1. 当前工作区保留批次（共 10 个核心/历史目录 + 活跃实验目录，约 13 GB，截至 2026-12-30）

| 研究阶段与定位 | 保留目录 | 说明与依赖关系 |
|---|---|---|
| **路线 A｜已知地图自主穿林与在线改道（Stage 8–9）** | `26-12-28-net_forest_transport/`、`26-12-29-net_online_transport/`、`26-12-29-net_replan_impact/`、`26-12-30-net_known_map/` | 核心地图/参考（`reviewmaps/`、`dev172/`、`extra/`）、`impulse.json` 硬依赖、跨区改道与最新已知密林 F3 诊断 |
| **路线 B｜未知森林在线感知与敏捷穿林（Stage 10–14）** | `26-12-29-net_lidar_transport/`、`26-12-30-net_agile/` | 未知森林激光雷达基线与最新 48 场敏捷对照（三连错位窄口 16/16） |
| **Stage 7 及过渡对照（含代码硬依赖）** | `26-12-27-net_stage7_capture/`、`26-12-27-net_stage78_generalization/`（已精简至 165 M）、`26-12-28-net_autonomous_capture/` | `autonomous/run.py` 依赖 `stage78_generalization/response/control.json` 与 `autonomous_capture/review/config.json`；`stage78_generalization` 保留全部 6 段视频、总结文档、最终统计 JSON 及 `R1.pt/R2.pt` 权重 |
| **对称网 L2 里程碑基线** | `26-12-25-net_transport-h813ix/` | 2 N 对称网 + 共享节点修复、载物三小圆 L2 独立突破记录 |

> **使用约定**：严禁在既有历史批次上直接覆写运行；复测或新实验请使用 `mktemp -d quality_reports/<topic>-XXXXXX` 新建独立输出目录。

## 2. 外部同盘精简归档（`../OmniDrones-Archive/`）

被 Stage 13–14 及平滑接触物理模型完全淘汰的早期历史数据（原 `2026-12-23/` 及 14 个早期过程批次）已于 2026-12-30 清理释放（约 23.8 GB）；历史代码仍可通过本地 Git 标签 `archive/before-cleanup-20261223`（`d72f5c2`）追溯。

当前外部归档 `../OmniDrones-Archive/2026-12-30/quality_reports/` 仅保留 2 项精简学术留底（共 **182 MB**，详见 [2026-12-30/README.md](../../OmniDrones-Archive/2026-12-30/README.md)）：
- `26-12-22-marts_reproduction`（5.0 M）：MARTS 论文三机复现完整基线与实录。
- `26-12-27-net_transport_stage56`（177 M，已瘦身）：Stage 5–6 报告、汇总表、`slew18/video/` 代表实录与 `planner/`（若需重跑旧 Stage 7，可将其中 `slew18/planner/` 软链回原路径）。

## 3. 查看归档或早期代码参考

- 查阅精简归档：直接只读访问 `../OmniDrones-Archive/2026-12-30/quality_reports/<batch>/`。
- 查看早期清理前代码：在仓库根目录运行 `git show archive/before-cleanup-20261223:<path>`。
