# 四机携网运输

从[仓库根目录初始化环境](../README.md)。`run.py` 运行双环 INDI 和四角受限分配，不训练策略。`transfer.py` 是早期托举和卸载对照，不是主入口。

```bash
out=$(mktemp -d "quality_reports/$(date +%y-%m-%d)-net_transport-XXXXXX")
python -m research.transport.run straight --config straight --base 5101000 --count 3 --output "$out"
python -m research.transport.analyze "$out"/straight-*.csv
python -m research.transport.run turn --config turn --base 5100480 --count 10 --output "$out"
python -m research.transport.run s --config s_curve --count 10 --output "$out"
```

不写 `--config` 时沿用旧入口默认值。指定后依次应用 [baseline](configs/baseline.yaml)、所选路线文件、命令行显式参数。`straight` 是直线回归，`turn` 是中档单弯开发参数（含 80 ms 绳端预判），`s_curve` 是初档 S 弯起点，均不代表独立验收通过。场地默认 `open`。`--ms 1` 切换复核步长，配对比较给 `analyze` 两份同场景 CSV。

原生录像由同一入口启用，保留原批次的 `--base`、`--count` 和参数，指定其中一个场景。按实际重跑结局标注，计分终止后继续实录至预定结束。

```bash
python -m research.transport.run straight --config straight --base 5101000 --count 3 --record-scene 5101000 --output "$out"
```

| 代码 | 职责 |
|---|---|
| [run.py](run.py) → [setup.py](setup.py) | 参数、场景、托举、卸载、制动 |
| [net_routes.py](../../omni_drones/planning/net_routes.py) | 轨迹、测量窗和可行性检查 |
| [net_transport.py](../../omni_drones/controllers/net_transport.py) → [net_indi.py](../../omni_drones/controllers/net_indi.py) | 跟踪、防摆、四角分配和旋翼控制 |
| [evaluation.py](evaluation.py) | 普通运行与 [record.py](record.py) 共用的计分循环 |
| [analyze.py](analyze.py) | 同名 JSON 和 CSV 的完整性、成功数、误差及安全失败 |

历史结果见 [开阔场地复测](../../quality_reports/26-12-23-net_open_transport/开阔场地四机运输复测_26_12_23.md)。
