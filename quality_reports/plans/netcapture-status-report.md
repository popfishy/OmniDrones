# NetCapture 多无人机绳网系统 — 项目状态报告

**日期:** 2026-07-03
**分支:** `net_capture`
**状态:** 2026-07-16 已完成修复与 GPU 回归；真实 4-env MAPPO 训练路径通过

---

## 0. 2026-07-16 更正

Stage 5 测试曾使用：

```python
_, rope_pos = rope_view.get_world_poses()
```

但该 API 返回 `(positions, orientations)`，所以 `rope_pos` 实际是四元数。报告中的 `(0.71, 0, 0.71)`、`(0.99, 0, -0.15)`、`(1.00, -0.01, 0.05)` 三组数据的范数均约为 1，进一步确认它们是姿态四元数的前三项，而不是世界坐标。

因此：

- “复杂约束图触发 GPU PhysX 把所有 rope segments 拉到固定错误坐标”的根因假说没有被现有证据支持。
- Stage 4 与 Stage 5 的结论不可直接比较：Stage 4 用 XformCache 读取位置，Stage 5 误读了 orientation。
- 旧 Stage 5 导出的 USD 和视频显示 drone↔rope、rope↔net 端点实际保持连接。
- 下文保留为历史排查记录，但其中基于“塌缩坐标”的结论均视为过期。

修正后的验证命令：

```bash
conda run --no-capture-output -n sim \
  python -u scripts/test_net_capture_scene.py --envs 1 --steps 150 --no-video
```

通过单环境后再运行 `--envs 4`，并以脚本输出的 top/internal_max/bottom anchor error 为准。

### 0.1 当前验证结论

- 旧 Stage 5 的“塌缩坐标”是 orientation 四元数，不是 position。
- 修正后 4 环境 post-reset 的 16 根绳全部保持连接，192 个绳段位置均不同。
- 150 步自由落体中系统正常下落；硬着陆后所有 drone↔rope、rope↔net 端点仍为亚毫米误差。少量内部 D6 约 `5.5 cm` 的残差是撞地后的求解残差，不应标记为“断绳”。
- 真实 `train.py` MAPPO 冒烟测试已通过：4 env、256 frames、多个 reset、一次策略更新、final eval 和 checkpoint 保存均完成，rollout 约 `551 FPS`。
- 训练应从 `scripts/` 目录启动；当前 `scripts/train.yaml` 的 Hydra searchpath 为 `file://../cfg`。

下面第 1 节起保留为历史排查记录，其 Stage 5 FAIL 和复杂约束图根因结论已经过期。

---

## 1. 项目目标

在 Nvidia Isaac Sim 4.1.0 / PhysX 5 GPU 平台上搭建一个强化学习环境：4 架 Hummingbird 无人机通过 12 段绳索链吊着一张 6×6 节点柔性网，协作飞行捕捉目标物体。

---

## 2. 核心问题

运行时动态创建场景后，GPU 物理初始化（`sim.reset()`）时绳索被拽飞，无人机和网子之间物理连接完全失效。

---

## 3. 分步验证结果

```
Stage 1: 两个小球 + FixedJoint         ✓ PASS
Stage 2: 无人机(去Articulation)+小球    ✓ PASS
Stage 3: 孤立12段D6绳索链              ✓ PASS
Stage 4: 1架无人机+1根绳索+1个重量球    ✓ PASS
Stage 5: 完整系统(4无人机+4绳索+6×6网)  ✗ FAIL
```

排除项：`createJoint` API、ArticulationRootAPI 跨域约束、D6 平动锁、GridCloner 路径、`_reset_idx` 复位、`reset_xform_properties` 干扰——全部排除。

---

## 4. 所有尝试过的方案及结果

| # | 方案 | 结果 |
|---|------|------|
| 1 | 显式覆盖 `localPos=(0,0,0)` | 绳索仍塌缩，位置改变但不修复 |
| 2 | 去掉 `ArticulationRootAPI` | 无效 |
| 3 | `FixedJoint` → 全锁 `D6`（两端） | "disjointed body transforms" 警告消失，但绳索仍塌缩 |
| 4 | D6 关节创建在绳索路径下（非 drone 引用内） | 无效 |
| 5 | GUI 预构建 USD + `AddReference` 加载 | 物理完全不生效（懒加载） |
| 6 | GUI 预构建 USD + `Sdf.CopySpec` | 物理 1 帧 snap 后冻结 |
| 7 | `open_stage()` 直接替换 stage | GPU Vulkan 崩溃 |
| 8 | 扁平化 USD（resolve all refs）+ `Sdf.CopySpec` | 物理 1 帧后冻结 |
| 9 | 关闭 `enableStabilization` | 无效（速度归零非 gradual） |
| 10 | `create_rope` 去掉父节点 `RotateXYZ(0,90,0)` | 绳索仍在 sim.reset() 时塌缩 |
| 11 | CPU 物理（`use_gpu=False`） | custom RigidPrimView device 不兼容，segfault |
| 12 | `is_articulation=False` + `RemoveAPI` + D6 关节 | 训练启动，CUDA illegal instruction crash |

---

## 5. 关键发现

### 5.1 GPU 物理的绳索塌缩

无论关节类型（Fixed/D6）、旋转方式（父节点/独立）、加载方式（动态创建/Sdf.CopySpec/AddReference），GPU 物理始终在 `sim.reset()` 时将绳索初始化为错误位置，然后执行一次 snap 后冻结。具体表现：

| 配置 | 塌缩位置 (rope seg_0) |
|------|---------------------|
| 原始 FixedJoint | (0.71, 0, 0.71) |
| 覆盖 localPos=(0,0,0) | (0.99, 0, -0.15) |
| D6 替代 FixedJoint | (1.00, -0.01, 0.05) |
| Flat USD + Sdf.CopySpec | (0.71, 0, 0.71) 附近 |

### 5.2 GUI vs Headless 的根本差异

同样的 USD 文件在 GUI 中物理完全正常，headless 中 1 帧后冻结。说明问题不在 USD 内容，而在 headless Kit App 初始化物理的方式。

### 5.3 训练尝试

最后一次配置（`is_articulation=False` + `RemoveAPI` + D6 关节替换 FixedJoint），训练启动后 CUDA crash（`illegal instruction`），无法获取训练结果。

---

## 6. 当前代码关键修改（相对原始代码）

### `omni_drones/utils/scene.py` — `create_rope()`
- 无人机端和网角端 FixedJoint 替换为全锁 D6（`_lock_d6_trans_and_rotx` + rotY/rotZ 也锁死）
- 显示覆盖 `localPos=(0,0,0)` 不信任 `createJoint` 自动计算

### `omni_drones/envs/net_capture/utils.py` — `spawn()`
- 恢复 `RemoveAPI(UsdPhysics.ArticulationRootAPI)` 调用
- 导入 `stage_utils`

### `omni_drones/envs/net_capture/net_capture.py` — `_design_scene()`
- 使用原始动态创建路径（`self.group.spawn()`）
- 设置 `self.drone.is_articulation = False`
- `_reset_idx` 简化为不做 pose/velocity 重置

### `omni_drones/views/__init__.py`
- 自定义 RigidPrimView，`set_world_poses()` 有 GPU/CPU 双路径 fallback

### `scripts/test_stage*.py`、`scripts/dump_frames.py`
- 5 个阶段验证脚本 + 逐帧位置检查脚本

---

## 7. 未尝试的方向

1. **换简单的 drone 模型**（如 Firefly/Crazyflie）：Hummingbird USD 内部结构可能增加初始化复杂度
2. **仅用 1 架无人机 + 1 根绳索 + 1 个网角**的最小化训练：确认小规模下 GPU 物理是否正常工作（Stage 4 已验证通过，但未做过完整训练循环）
3. **不使用 D6 绳索**，改用力模型（弹簧-阻尼力）连接无人机和网子角点：彻底绕开复杂关节图
4. **升级 Isaac Sim 到 4.2+**：可能修复了相关的 GPU 物理 bug
5. **TGS vs PGS 求解器**：切换 solver 类型试验
