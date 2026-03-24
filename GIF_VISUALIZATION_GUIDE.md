# GIF 动画输出使用说明

## 功能概述

画图函数已更新为支持两种输出模式：
1. **静态图片模式** - 当环境完成时输出最终的 3D 图像和俯视图
2. **GIF 动画模式** - 定期记录轨迹快照，完成时合成为 GIF 动画

## 配置方法

在 `src/config/env_config.yaml` 中修改以下参数：

```yaml
# GIF 动画输出配置
enable_gif: false        # 是否启用GIF输出
                         # true  - 生成 GIF 动画
                         # false - 生成静态图片（默认）
gif_interval: 5          # 每 N 步记录一个快照用于GIF生成
                         # 值越大，GIF 帧数越少，文件越小
                         # 值越小，GIF 帧数越多，细节越丰富
```

## 使用示例

### 方式 1: 输出静态图片（默认）

```yaml
enable_gif: false
```

当第 0 个环境完成 episode 时，会在 `results/payload/` 目录下生成：
- `MMDD_HHMMSS.png` - 3D 轨迹图
- `payload_trajectory_env0_topdown_MMDD_HHMMSS_stepsXXX.png` - 俯视图

### 方式 2: 输出 GIF 动画

```yaml
enable_gif: true
gif_interval: 5          # 每 5 步记录一个快照
```

**工作流程：**
1. 环境运行过程中，每 5 步自动记录一个完整的环境快照
2. 当第 0 个环境的 episode 完成时（done=True）
3. 系统收集所有快照，为每个快照生成图像
4. 将所有图像合成为 GIF 动画
5. GIF 保存至 `results/payload/trajectory_animation_MMDD_HHMMSS.gif`

## 输出文件说明

### 静态图片模式
- **3D 图像** (`MMDD_HHMMSS.png`)
  - 显示完整的轨迹、参考轨迹、无人机、负载、障碍物
  - 包含详细的状态信息文本框

- **俯视图** (`payload_trajectory_env0_topdown_*.png`)
  - XY 平面投影
  - 便于快速查看轨迹是否与障碍物相交

### GIF 动画模式
- **GIF 文件** (`trajectory_animation_MMDD_HHMMSS.gif`)
  - 包含多个时间步的帧
  - 每帧显示 500ms
  - 帧数 = episode 总步数 / gif_interval

## 建议配置

| 应用场景 | 配置 | 说明 |
|---------|------|------|
| 文件大小重要 | `gif_interval: 20` | 减少帧数，文件更小 |
| 细节要求高 | `gif_interval: 2` | 增加帧数，动画更平滑 |
| 平衡方案 | `gif_interval: 5` | 推荐值，文件大小适中 |
| 调试用 | `gif_interval: 1` | 最多帧数，看每一步变化 |

## 技术细节

### 快照记录机制
- 在 `_record_gif_snapshot()` 中，每隔 `gif_interval` 步记录一次：
  - 负载位置和四元数
  - 轨迹点列表
  - 无人机位置
  - 当前的轨迹索引、奖励等信息

### GIF 生成流程
1. 遍历所有快照
2. 调用 `_generate_snapshot_frame()` 为每个快照生成 matplotlib Figure
3. 使用 PIL 库合成为 GIF（500ms/帧，无限循环）
4. 删除临时图像文件

## 故障排除

### 问题 1: 没有生成 GIF
**检查项：**
- [ ] `enable_gif: true` 是否设置正确
- [ ] episode 是否真的完成（done=True）
- [ ] 是否有足够的快照（至少 2 个）

### 问题 2: GIF 文件过大
**解决方案：**
- 增大 `gif_interval` 值（例如改为 10 或 20）
- 这会减少 GIF 帧数，降低文件大小

### 问题 3: PIL/Pillow 导入错误
**解决方案：**
- 代码会自动尝试安装 pillow
- 如果自动安装失败，手动安装：`pip install pillow`

## 性能影响

| 模式 | 内存占用 | 运行速度 | 输出大小 |
|------|---------|---------|---------|
| 静态图片 | 低 | 快 | ~1-2 MB |
| GIF（interval=5） | 中 | 快 | ~5-10 MB |
| GIF（interval=2） | 中 | 快 | ~15-30 MB |
| GIF（interval=1） | 中 | 快 | ~30-100 MB |

快照记录只占用较小的内存（只存储关键数据），不会显著降低训练速度。

## 更新日志

- **v1.0** - 初始实现
  - 支持 GIF 和静态图片两种输出模式
  - 可配置快照间隔
  - 自动处理临时文件
