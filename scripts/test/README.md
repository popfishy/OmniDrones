# Scripts Tests

NetCapture 测试脚本统一放在此目录。从项目根目录运行：

```bash
python scripts/test/test_netcapture_capture_contract.py
python scripts/test/test_netcapture_learning_contract.py
```

GPU/Isaac Sim 场景测试：

```bash
python scripts/test/test_net_capture_scene.py --envs 1 --no-video
python scripts/test/test_net_capture_cloth_scene.py \
  --envs 1 --resets 2 --steps 20 --no-video --skip-log-check
```

- `test_netcapture_capture_contract.py`：捕获几何、代理力、速度奖励和性能门控。
- `test_netcapture_learning_contract.py`：旧奖励契约和有界动作分布回归。
- `test_net_capture_scene.py`：旧 NetCapture 刚体场景完整性。
- `test_net_capture_cloth_scene.py`：NetCaptureCloth GPU 物理、reset 和 RTX 回归。
