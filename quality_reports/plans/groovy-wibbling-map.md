# NetCapture 绳索断开 — 渐进式验证报告

**状态:** 验证完成，根因定位中
**日期:** 2026-06-30
**分支:** `net_capture`

## 1. 背景

NetCapture 多无人机绳网系统在训练视频第 0 帧出现绳索断开的问题。此前已修复了 4 个已知 bug（`reset_thres` 帧-0 自杀、target/arrow XFormPrimView 警告、z_drone 对齐、D6 平动锁），并尝试移除 `ArticulationRootAPI`——仍然无效。

**核心假设:** 问题出在 `FixedJoint`（无人机 base_link ↔ rope seg_0），而非 D6 链条或网角连接。

**验证策略:** 从最简单的单个组件开始，逐步组合，直到找出导致断裂的那一步。

## 2. 测试环境配置

- 无人机: Hummingbird (NetCapture.yaml 默认)
- 网子: 6×6 节点, spacing=0.25m
- 绳索: 12 段/根, link_length=0.1m
- 所有 prim 在 `_design_scene()` 中创建（在 `sim.reset()` 之前），保证物理正确初始化
- 使用 `IsaacEnv.render(mode="rgb_array")` 录制视频
- 使用 `UsdGeom.XformCache` 读取世界坐标（非局部 `xformOp:translate`）

## 3. 分步测试结果

```
Stage 1: 两个小球 + FixedJoint         ✓ PASS
    ↓
Stage 2: 无人机(去Articulation)+小球    ✓ PASS
    ↓
Stage 3: 孤立12段D6绳索链              ✓ PASS
    ↓
Stage 4: 1架无人机+1根绳索+1个重量球    ✓ PASS
    ↓
Stage 5: 完整系统(4无人机+4绳索+6×6网)  ✗ FAIL
```

### Stage 1 — 两个 RigidBody + FixedJoint

**测试目标:** `script_utils.createJoint("Fixed", ...)` 在当前 SDK 版本是否正常工作。

**场景:** 锚点球 A (mass=100, disableGravity) 固定在 (0,0,2.0)；球 B (mass=0.1) 在 (0,0,1.5) 通过 FixedJoint 连接。

| 指标 | 结果 |
|------|------|
| 最终距离 | 0.500m (恒定) |
| 判定 | **PASS** ✓ |
| 结论 | `createJoint` 基础功能正常，FixedJoint 可以可靠连接两个独立 RigidBody |

### Stage 2 — 无人机(去 ArticulationRootAPI) + 小球 + FixedJoint

**测试目标:** 移除 `ArticulationRootAPI` 后，FixedJoint 连接无人机 base_link 是否能正常工作。

**场景:** 1 架 Hummingbird 从 USD spawn 到 (0,0,3.0)，移除 ArticulationRootAPI，小球在同一位置通过 FixedJoint 连接。

| 指标 | 结果 |
|------|------|
| 最终距离 | 0.000m |
| 判定 | **PASS** ✓ |
| 结论 | 去除 Articulation 后的无人机 base_link 可以正常通过 FixedJoint 连接独立 RigidBody，跨域约束不是 root cause |

### Stage 3 — 孤立 12 段 D6 绳索链

**测试目标:** 绳索链的 D6 关节（含平动锁 `_lock_d6_trans_and_rotx`）是否结构完整。

**场景:** 锚点球 (0,0,3.0) → rope xform RotateXYZ(0,90,0) → 12 段 capsule（间距 0.75×0.1m）→ D6 关节（rotY/rotZ: ±110°, damping=10, stiffness=1）→ 重量球 (mass=0.1)。

| 指标 | 数值 | 判定 |
|------|------|------|
| seg_0 位置 | (0,0,3.00) | ✓ |
| seg_11 位置 | (0,0,2.18) | ✓ |
| 段间最大间距 | 0.075m (=0.75×0.1) | ✓ |
| 锚点↔seg_0 间隙 | 0.000m | ✓ |
| seg_11↔重量间隙 | 0.000m | ✓ |
| **判定** | **PASS** ✓ | |
| 结论 | D6 绳索链结构完整，平动锁生效，两端 FixedJoint 正常 |

### Stage 4 — 1 架无人机 + 1 根完整绳索 + 1 个重量球

**测试目标:** 最小化复现生产路径——drone_base_link → FixedJoint → seg_0 → D6×11 → seg_11 → FixedJoint → weight。

**场景:** 1 架 Hummingbird (去 Articulation, (0,0,3.0)) + 1 根完整绳索链 + 重量球。

| 指标 | 数值 | 判定 |
|------|------|------|
| drone↔seg_0 间隙 | 0.000m | ✓ |
| 段间最大间距 | 正常 | ✓ |
| seg_11↔重量间隙 | 0.000m | ✓ |
| **判定** | **PASS** ✓ | |
| 结论 | 最小化生产路径完全正常，各组件组合（1 无人机 + 1 绳索 + 重量）没有问题 |

### Stage 5 — 完整 NetCapture 系统

**测试目标:** 4 架无人机 + 4 根绳索 + 6×6 网子的完整系统。

**场景:** 直接用 `NetCapture(cfg, headless=True)` 创建，num_envs=1。

| 指标 | 数值 |
|------|------|
| drone_0↔rope[0] | **3.152m** ✗ |
| drone_1↔rope[12] | **2.858m** ✗ |
| drone_2↔rope[24] | **3.152m** ✗ |
| drone_3↔rope[36] | **2.858m** ✗ |
| **判定** | **FAIL** ✗ |

**关键细节：**
- 4 架无人机在正确的角落位置：(-0.62, ±0.62, 3.49) 和 (0.62, ±0.62, 3.49)
- 4 根绳索的 seg_0 **全部在同一位置**：(0.71, 0.00, 0.71)
- USD Stage 中绳索位置完全正确（XformCache 验证）
- RigidPrimView（GPU 物理状态）中绳索位置错误
- 不调用 `env.reset()`（跳过 `_reset_idx`）也无法修复——问题在更早的 `sim.reset()` 阶段
- FixedJoint 的 body0/body1 关系全部正确（USD 检查验证）

## 4. 诊断过程关键发现

### 4.1 排除的因素

| 怀疑项 | 验证方法 | 结论 |
|--------|---------|------|
| `createJoint` 本身有问题 | Stage 1 | ✗ 排除 |
| ArticulationRootAPI 跨域约束 | Stage 2 | ✗ 排除 |
| D6 平动锁缺失 | Stage 3 | ✗ 排除（锁已生效） |
| 单组件间 FixedJoint 失效 | Stage 4 | ✗ 排除 |
| `_reset_idx` 复位导致 | 跳过 env.reset() 仍 FAIL | ✗ 排除 |
| GridCloner 克隆关节路径错误 | USD 直接检查 body 关系 | ✗ 排除（全部正确） |
| `reset_xform_properties` 干扰 | 设为 False 仍 FAIL | ✗ 排除 |

### 4.2 精确定位

问题发生的时间窗口：**`sim.reset()` 初始化物理世界时**

- USD Stage 层面一切正确（关节路径、prim 位置均正确）
- 但 GPU 物理引擎初始化后，4 根绳索的物理体全部塌缩到同一点
- 单独 1 根绳索 + 1 架无人机（Stage 4）不触发该问题
- 4 根绳索 + 网子（Stage 5）触发——多约束图初始化时 GPU 物理引擎出错

## 5. 结论

**单独组件（Stage 1-4）全部通过，完整系统（Stage 5）在 `sim.reset()` 物理初始化阶段失败。** 不是关节创建问题、不是跨域约束问题、不是 D6 配置问题、不是 GridCloner 克隆问题。

根因指向 **PhysX GPU 物理引擎在处理复杂多约束图初始化时的 bug**：当 4 架无人机 + 4 根 12 段绳索（每根含 11 个 D6 关节 + 2 个 FixedJoint）+ 6×6 网子（含 36 个节点 + 大量 D6 边关节）组合在一起时，`sim.reset()` 的物理初始化将绳索物理体拉到了错误位置。

可能的后续方向：
1. 尝试用 CPU 物理 (`use_gpu: false`) 验证是否为 GPU 特有问题
2. 减少系统规模（2 架无人机 + 2 绳索 + 3×3 网）逐步测试触发阈值
3. 在 `createJoint` 后显式设置 `localPos0`/`localPos1` 覆盖自动计算的锚点（`createJoint` 使用 XformCache 计算，在复杂层级中可能产生偏差）
