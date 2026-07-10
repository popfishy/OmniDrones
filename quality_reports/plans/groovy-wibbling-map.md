# NetCapture Refactor: Align with TransportHover Pattern

**Status:** DRAFT
**Date:** 2026-07-10
**Branch:** `net_capture`

## Context

NetCapture 的 `_design_scene` 和 `_reset_idx` 与 TransportHover 使用不同的 API 模式。TransportHover 将 drones 放在 Group Xform 内部（同一 articulation 树），而 NetCapture 将 drones 放在 env_0 层级（Group 外部），导致跨层级 D6 约束。目标是将 NetCapture 的代码模式对齐到 TransportHover，减少跨层级约束。

**根本约束**：Net 网格有四边形循环，不能成为 PhysX articulation。所以 Group 不能像 TransportHover 那样做单一 ArticulationRoot。但可以将 drones/ropes/corner_nodes 组织为 articulation 子树。

## 已知死胡同（不要重复）

1. PBD particle rope（整个分支已废弃）
2. Sdf.CopySpec / AddReference / open_stage（物理不生效或 GPU 崩溃）
3. CPU physics（custom RigidPrimView 设备不兼容）
4. enableStabilization=False（无效）
5. 去掉 RotateXYZ(0,90,0)（无效）
6. 显式 localPos=(0,0,0) 覆盖（改塌缩位置但不修复）

## 方案

### Phase 1: 将 drones 移到 Group Xform 内部（核心架构对齐）

**目标**：匹配 TransportHover 的层级模式

**改动文件**：

`omni_drones/envs/net_capture/utils.py` — `NetCaptureGroup.spawn()`:
- 将 drone prim path 从 `/World/envs/env_0/hummingbird_N` 改为 `/World/envs/env_0/Group_0/hummingbird_N`
- `drone_translations[i]` 作为 Group-relative 坐标（去掉 `translation +`）
- 将 `exclude_from_articulation=True` 改为 `False`（不再有跨 articulation 边界）

`omni_drones/envs/net_capture/utils.py` — `NetCaptureGroup.initialize()`:
- 将 drone initialize regex 从 `/World/envs/.*/hummingbird_*` 改为 `{self.prim_paths_expr}/hummingbird_*`

`omni_drones/envs/net_capture/net_capture.py` — `_reset_idx()`:
- 去掉对 `init_drone_pos` 加 `self.envs_positions` 的操作（现在 drone 的 world pos 已包含 Group 偏移）

**验证**：`dump_frames.py` 无报错，drone 位置正确

---

### Phase 2: 对齐 Target 创建方式

**目标**：用 `DynamicCuboid` 替代手动 `create_prim` + `UsdGeom.Capsule`

**改动文件**：

`omni_drones/envs/net_capture/net_capture.py` — `_design_scene()` (lines 186-214):
```python
from omni.isaac.core.objects import DynamicCuboid

DynamicCuboid(
    "/World/envs/env_0/target",
    translation=torch.tensor([0., 0., 2.0]),
    scale=torch.tensor(self.cfg.task.target_size),
    color=torch.tensor([0.8, 0.1, 0.1]),
)
kit_utils.set_collision_properties("/World/envs/env_0/target", collision_enabled=False)
kit_utils.set_rigid_body_properties("/World/envs/env_0/target", disable_gravity=True)
```

同时移除手动创建的 Capsule arrow（target_heading）— 后续可用 `_create_frame` 替代。

**验证**：`target.get_world_poses()` 返回有效数据，GUI 中 target 可见

---

### Phase 3: 对齐 `_reset_idx` 模式

**目标**：简化 _reset_idx，减少手动逐个 body 复位

**改动文件**：

`omni_drones/envs/net_capture/net_capture.py` — `__init__`:
- 添加 `self.init_velocities = torch.zeros_like(self.drone.get_velocities())` 等速度初始化

`omni_drones/envs/net_capture/net_capture.py` — `_reset_idx()`:
- 先调 `self.group._reset_idx(env_ids)`
- 再调 `self.drone._reset_idx(env_ids)`
- 统一 offset 应用到所有 bodies（保持现有逻辑但简化索引计算）
- 添加 `set_velocities` 清零（匹配 TransportHover pattern）

`omni_drones/envs/net_capture/utils.py` — `NetCaptureGroup._reset_idx()`:
- 扩展 stub 方法：清零内部速度缓存

**验证**：reset 后位置与 init 一致，无 GPU API 错误

---

### Phase 4（如需要）: Solver 调参

**目标**：如果上述改动后绳索仍然塌缩，调整物理参数

- 减少 net edge spring stiffness（`edge_stiffness: 0.1`，当前 1.0）
- 减少 net grid 尺寸（如 2x2 → 4x4 渐进测试）
- 添加 post-reset warmup steps（在 `sim.reset()` 后跑 N 帧让 spring 收敛）

---

## 不改动的部分

- `scene.py` 中 `create_rope` / `create_net` 的 D6 关节逻辑（已验证）
- `is_articulation=False` 保持（net 有循环不能进 articulation）
- `views/__init__.py` 的 RigidPrimView 自定义逻辑（已在用）

## 验证

1. `python scripts/dump_frames.py` — 确认绳索/网子位置正确
2. `python scripts/test_net_capture_scene.py --envs 1` — 单环境完整测试
3. 如果单环境通过 → 多环境测试 `--envs 4`
