# NetCapture 场景搭建代码分析

**日期:** 2026-07-10
**分支:** `net_capture`

---

## 2026-07-17 绳索端点几何更正（最新）

2026-07-16 的实现解决了 GPU reset、绳索塌缩误判和端点全锁过约束，但仍把端点 D6 的平移锚点设置在刚体中心。约束本身没有断开；视频中的“绳索末端高于无人机”来自首段胶囊中心与无人机中心重合，导致约 `4.5 cm` 的胶囊半长穿过机身。

当前实现已改为：

- 无人机侧锚点：`base_link` 局部 `(0, 0, -0.06)`，位于 Hummingbird 机身包围盒最低点下方约 `4.5 mm`。
- 绳索侧锚点：首段局部 `(-0.045, 0, 0)`、末段局部 `(+0.045, 0, 0)`，对应胶囊真实物理端点。
- 12 段绳索挂点跨度：`0.915 m`；无人机相对绳网中心高度：`0.975 m`；首段中心相对绳网高度：`0.870 m`。
- `scripts/test_net_capture_scene.py` 与 checkpoint 评估不再比较刚体中心，而是用每个刚体的世界姿态变换 local anchor 后计算真实 D6 锚点残差。
- `create_rope(enable_collision=...)` 现在真实写入 `physics:collisionEnabled`。

1 环境和 4 环境 GPU 自由落体 150 步均通过；旧 checkpoint 回放及 Isaac RTX 抽帧也确认绳索终止于无人机下方。下文关于 `seg_0` 中心与 drone 中心重合、`z_drone=0.825 m` 的说明仅适用于旧实现。

---

## 2026-07-16 诊断更正（重要）

此前“GPU PhysX 在 `sim.reset()` 后把 rope segments 塌缩到 `(0.71, 0, 0.71)`”的结论不成立。Stage 5 诊断脚本把 `RigidPrimView.get_world_poses()` 的返回值读反了：

```python
# API 返回 (positions, orientations)
positions, orientations = view.get_world_poses()

# 旧脚本错误写法
_, rope_pos = view.get_world_poses()  # 实际取到 orientations
```

报告中的三组所谓“塌缩位置”都具有单位四元数特征：

| 旧报告中的“位置” | 三分量范数 | 实际含义 |
|---|---:|---|
| `(0.71, 0, 0.71)` | `1.004` | 约为绕 Y 轴 90° 的四元数前三项 |
| `(0.99, 0, -0.15)` | `1.001` | 物理结算后的姿态四元数前三项 |
| `(1.00, -0.01, 0.05)` | `1.001` | 接近单位姿态的四元数前三项 |

这也解释了为什么修改 joint/localPos 后“塌缩坐标”会变化：变化的是 rope segment 的姿态，不是所有刚体被搬到了同一个世界坐标。

独立证据：旧 Stage 5 测试结束后导出的 `outputs/test_net_capture_1envs.usd` 中，env_0 的实际世界位置为：

- drone_0 base_link: `(-0.6250, 0.6250, 3.8250)`
- rope_0 seg_0: `(-0.6250, 0.6250, 3.8181)`，距 drone 约 `6.9 mm`
- rope_0 seg_11 与 net corner 的距离约 `0 mm`

旧视频抽帧也显示 4 根绳索和网保持连接。因此 Stage 4 PASS / Stage 5 FAIL 的主要差异来自测试方法：Stage 4 用 `UsdGeom.XformCache` 读取真实位置，Stage 5 却读取了姿态返回值。

已修复：

- `scripts/test_net_capture_scene.py` 正确读取 `(rope_pos, rope_rot)`，并检查端点与每个内部 D6 joint 的世界 anchor 误差。
- `scripts/dump_frames.py` 正确读取 rope positions。

当前真正需要验证的是：最新 Group 层级重构在有 GPU 的 Isaac Sim 进程中，post-reset 和 post-physics 的 joint anchor 误差是否持续低于阈值，以及 RL reset/action 循环是否稳定；不应再以 `(0.71, 0, 0.71)` 作为塌缩证据。

验证已于 2026-07-16 完成：4 环境真实 MAPPO 冒烟训练成功运行 256 frames，并经历多次 episode reset。当前实现中 drones、ropes、net 都位于各自 `Group_0` 下；物理 views 使用 `reset_xform_properties=False`，绳端为允许弯曲的点连接。下文关于“drone 不在 Group 内”和 `reset_xform_properties=True` 的内容仅描述旧版本。

---

## 一、入口：`net_capture.py` — `_design_scene()` (第 160-202 行)

```
IsaacEnv 框架:
sim.reset() 之前 → _design_scene() 创建模板场景 env_0
sim.reset() 之后 → GridCloner 克隆 env_0 → N 个环境副本
```

**创建流程：**

```python
# 第 161-165 行: 从注册表创建无人机 Python 对象
self.drone, self.controller = MultirotorBase.make(
    drone_model_cfg.name,           # YAML: "Hummingbird"
    drone_model_cfg.controller      # YAML: "LeePositionController"
)
self.drone.is_articulation = False  # 强制用 RigidPrimView（不通过 articulation solver）

# 第 167-176 行: 构建 NetCaptureGroup 配置
group_cfg = NetCaptureCfg(
    num_drones=4, net_rows=6, net_cols=6,
    net_spacing=0.25, rope_links=12,
    rope_link_length=0.1,           # 从 YAML 传入（之前被 dataclass 默认值 0.06 覆盖——已修复）
)

# 第 176 行: 创建 Group 实例
self.group = NetCaptureGroup(drone=self.drone, cfg=group_cfg)

# 第 178 行: 全局场景（地面、灯光）
scene_utils.design_scene()

# 第 180 行: 🔑 核心——构建所有 prim 和关节
self.group.spawn(translations=[(0, 0, 3.0)], enable_collision=True)
```

**`spawn()` 之后的初始化（`__init__` 第 112-158 行）：**
```python
super().__init__(cfg, headless)     # IsaacEnv 初始化 → sim.reset() 在这里被调用
self.group.initialize()             # 创建 RigidPrimView（必须在 sim.reset() 之后）
# 捕获所有刚体的初始位姿（用于后续 _reset_idx）
self.init_drone_pos, ... = self.drone.get_world_poses(clone=True)
```

---

## 二、核心：`utils.py` — `NetCaptureGroup.spawn()` (第 97-199 行)

### 2.1 Group 容器 (第 112-119 行)

```python
xform = prim_utils.create_prim(
    prim_path="/World/envs/env_0/Group_0",  # Group 的世界位置
    translation=(0, 0, 3.0),                # 所有子 prim 以此为原点
)
```

Group 是所有绳索和网子的父节点。无人机不在 Group 内——它们在 env_0 层级（为了让 GridCloner 正确克隆）。

### 2.2 创建网子 (第 121-131 行)

```python
net_info = scene_utils.create_net(
    xform_path="/World/envs/env_0/Group_0/net",  # Group 的子节点
    rows=6, cols=6, spacing=0.25,
    node_mass=0.01, corner_mass=0.02,
)
```

网子在 Group 局部坐标的 z=0 平面：
- 36 个球体节点，按 rows×cols 排列
- 节点间用 D6 关节连接（仅 rotY/rotZ 自由，带 spring drive）
- 四角节点质量 0.02kg，普通节点 0.01kg

### 2.3 计算无人机位置 (第 133-148 行)

```python
corner_indices = [(0,0), (0,5), (5,0), (5,5)]  # 四个角
z_drone = (12-1) * 0.1 * 0.75 = 0.825          # 绳索全长
```

无人机被放置在网子四角的正上方，z_drone = 0.825m：
- drone_0: Group 局部 (-0.625, +0.625, 0.825)
- drone_1: Group 局部 (+0.625, +0.625, 0.825)
- drone_2: Group 局部 (-0.625, -0.625, 0.825)
- drone_3: Group 局部 (+0.625, -0.625, 0.825)

世界坐标 = Group 世界 (0,0,3.0) + Group 局部 = (-0.625, 0.625, 3.825)

### 2.4 生成无人机 (第 150-169 行)

```python
drone_path = "/World/envs/env_0/hummingbird_{i}"
drone_prim = self.drone.spawn(
    translations=translation + drone_translations[i],  # 绝对世界坐标
    prim_paths=[drone_path],
)

# 第 167-169 行: 移除 ArticulationRootAPI
drone_root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
```

**关键点：** 无人机 spawn 用 `create_prim(usd_path=hummingbird.usd)`——它加载 USD 引用。`translation` 参数设置的是 drone **根节点**的平移，不是 `base_link`。`base_link` 在 drone 的 USD 层级中局部位置为 (0,0,0)，所以 drone 根节点和 base_link 的**世界位置相同**。

`RemoveAPI` 把 PhysX articulation 降级为独立 RigidBody——`apply_action` 通过 `RigidPrimView.apply_forces()` 施加力，而非 articulation solver。

### 2.5 生成绳索 (第 183-194 行)

```python
rope_translation = drone_translations[i].tolist()
# drone_translations[0] = (-0.625, 0.625, 0.825)  —— Group 局部坐标

scene_utils.create_rope(
    xform_path=f"{prim_path}/rope_{i}",  # Group/rope_i
    translation=rope_translation,         # Group 局部坐标
    from_prim=corner_node,               # 网角节点 → seg_11（底部）
    to_prim=drone_base_link,             # drone base_link → seg_0（顶部）
    num_links=12, link_length=0.1,
)
```

绳索 xform 在 Group 局部 (x_i, y_i, 0.825)。内部 `create_rope` 做了：

1. 父 xform: `RotateXYZ(0, 90, 0)` 使胶囊沿 X 方向 → 旋转到世界 -Z（向下）
2. 12 个胶囊体: 沿局部 X 方向 `(i * 0.75 * L, 0, 0)`，间距 0.075m（25% 重叠）
3. D6 关节: 相邻段之间，transX/Y/Z + rotX 锁死，rotY/rotZ 自由 ±110°，带 spring drive
4. 一端 D6（等效 FixedJoint）连 drone base_link，一端 D6 连网角节点

**坐标对齐：**
- seg_0 中心在 rope xform 局部 (0,0,0) → 世界 = rope xform 世界 = drone base_link 世界 ✓
- seg_11 中心在局部 (0.825, 0, 0) → 世界 z = 3.825 - 0.825 = 3.0 → 网角 z = 3.0 ✓

### 2.6 视图初始化 `initialize()` (第 214-243 行)

```python
self.drone.initialize(f"/World/envs/.*/{self.drone.name.lower()}_*")

self.net_nodes_view = RigidPrimView(
    f"{self.prim_paths_expr}/net/node_*",   # /World/envs/.*/Group_.*/net/node_*
    reset_xform_properties=True,
)

self.rope_segs_view = RigidPrimView(
    f"{self.prim_paths_expr}/rope_*/seg_*", # /World/envs/.*/Group_.*/rope_*/seg_*
    reset_xform_properties=True,
)
```

`reset_xform_properties=True` 确保 GPU 和 CPU 物理路径都能找到 xformOp。视图创建在 `sim.reset()` **之后**（`__init__` 第 112-114 行）。

---

## 三、坐标系统总结

```
世界坐标系:
  Group                     (0, 0, 3.0)
    net xform               (0, 0, 0) Group 局部位 ← 网子节点在 z=0
    rope_N xform            (x_i, y_i, 0.825) ← 旋转 90°Y，胶囊 X → 世界 -Z
      seg_0                 局部 (0,0,0)     → 世界 = drone 位置 ✓
      seg_11                局部 (0.825,0,0) → 世界 z = 3.0 = 网角 z ✓
  drone_N                   (x_i, y_i, 3.825) 世界 ← env_0 层级，不在 Group 内
    base_link               局部 (0,0,0)     → 世界 = drone 位置
    rotor_0..3              revolute 关节连接
```

---

## 四、已知问题与当前状态

**已验证的根本矛盾：**
- `createJoint` 创建时世界坐标对齐（`world_dist=0.000m`）
- `sim.reset()` 时 GPU 物理将绳索初始化到错误位置（全部回到 (1.00, 0, 0.05) 附近）
- GUI 中相同场景完全正常

**当前的修改尝试（全部在代码中）：**
1. `_design_scene`: `is_articulation = False`（第 165 行）
2. `spawn`: `RemoveAPI(ArticulationRootAPI)` 启用（第 167-169 行）
3. `scene.py` `create_rope`: 两端 FixedJoint 替换为全锁 D6 + localPos 覆盖
4. `_reset_idx`: 不重置 pose/velocity（避免 GPU API 非法调用）
