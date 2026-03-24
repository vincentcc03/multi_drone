# 代码实现层面：距离与奖励的具体计算过程

## 文件位置
- **主文件**：`src/envs/env.py`
- **配置文件**：`src/config/env_config.yaml`
- **奖励计算**：`_compute_reward()` 方法 (第300行开始)
- **碰撞检测**：`_check_done()` 方法

---

## 1. 物理参数初始化 (`__init__` 方法)

```python
# 行：110-120
self.obstacle_pos = torch.tensor(self.config.get("obstacle_pos", []), 
                                 dtype=torch.float32, device=self.device)
                                 # 形状：(N, 2) - 障碍物平面位置
self.obstacle_r = self.config.get("obstacle_r", 0.1)              # 障碍物半径
self.drone_radius = self.config.get("drone_radius", 0.125)        # 无人机半径
self.r_payload = self.config.get("r_payload", 0.25)               # 负载半径

# 避障参数初始化（代码中调用时使用）
safe_distance = self.config.get("avoid_safe_distance", 0.05)      # 安全距离阈值
avoid_sigma = self.config.get("avoid_penalty_sigma", 0.02)        # 平滑尺度
obs_avoid_weight = self.config.get("obs_avoid_weight", 0.5)       # 无人机-障碍物权重
drone_avoid_weight = self.config.get("drone_avoid_weight", 5.0)   # 无人机-无人机权重
```

**配置文件 (`env_config.yaml`)：**
```yaml
# 无人机参数
drone_radius: 0.15         # 无人机半径 (m)
r_payload: 0.25            # 负载半径 (m)

# 障碍物参数
obstacle_pos:              # 障碍物位置 (只有x,y坐标)
  - [1.7, 1.15]
  - [0.3, 3.05]
obstacle_r: 0.65           # 障碍物半径 (m)

# 终止条件
collision_tolerance: 0.01  # 碰撞容忍度 (m)
```

---

## 2. 无人机位置计算

### 2.1 绳子几何关系

```python
# 行：650-680（在 _check_done 方法中）

# 负载挂载点（世界坐标）
p_load = self.payload.state[:, 0:3]         # (B, 3) - 负载中心
q_load = self.payload.state[:, 6:10]        # (B, 4) - 负载四元数
R_l = quat_to_rot(q_load)                   # (B, 3, 3) - 负载坐标系到世界坐标系的旋转矩阵

# 绳子在负载上的挂载点（负载坐标系）
# self.cable.r_i 形状为 (4, 3)，代表4条绳子的挂载点

# 将挂载点从负载坐标系变换到世界坐标系
attach_world = torch.einsum('bij,nj->bni', R_l, self.cable.r_i) + p_load.unsqueeze(1)
# 结果形状：(B, 4, 3) - B个环境中4条绳子的世界坐标位置

# 无人机（绳子另一端）的位置
self.drone_pos  # 形状：(B, 4, 3) - B个环境中4个无人机的世界坐标
```

**几何含义：**
```
                Drone (UAV)                    <- 无人机位置
                    ↑
                    | 绳子长度 L
                    |
                ┌───┴───┐
               /  负载   \              <- 负载（圆盘）
              |   (圆盘)  |
               \         /
                └───┬───┘
```

---

## 3. 距离计算过程

### 3.1 三级距离计算架构

```python
# ========== 第一级：计算所有类型距离 ==========

# 1) 负载与障碍物
payload_xy = current_pos[:, :2].unsqueeze(1)        # (B, 1, 2)
obs_pos = self.obstacle_pos.unsqueeze(0).expand(B, -1, -1)  # (B, N, 2)
dist_payload_obs = torch.norm(payload_xy - obs_pos, dim=2)   # (B, N)
self.payload_obstacle_min_dist, _ = torch.min(dist_payload_obs, dim=1)  # (B,)

# 2) 无人机与障碍物
drone_xy = self.drone_pos[:, :, :2].unsqueeze(2)    # (B, 4, 1, 2) 四个无人机
obs_pos_expanded = obs_pos.unsqueeze(1)             # (B, 1, N, 2) N个障碍物
dist_drone_obs = torch.norm(drone_xy - obs_pos_expanded, dim=3)  # (B, 4, N)
self.min_drone_obstacle_dist, _ = torch.min(dist_drone_obs, dim=2)  # (B, 4)

# 最小距离（所有无人机中最近的）
self.min_drone_obstacle_dist_scalar = self.min_drone_obstacle_dist.min(dim=1).values  # (B,)

# 3) 无人机与无人机
pos_i = self.drone_pos.unsqueeze(2)                 # (B, 4, 1, 3)
pos_j = self.drone_pos.unsqueeze(1)                 # (B, 1, 4, 3)
dist_drone_drone = torch.norm(pos_i - pos_j, dim=-1)  # (B, 4, 4)
# 忽略对角线（自身距离）
mask = ~torch.eye(4, dtype=torch.bool, device=dist.device).unsqueeze(0)
dist_masked = dist_drone_drone.masked_fill(~mask, float('inf'))
self.min_drone_drone_dist = dist_masked.min(dim=2).values.min(dim=1).values - self.drone_radius * 2  # (B,)
```

---

## 4. 奖励惩罚计算

### 4.1 核心公式实现

```python
# 文件：src/envs/env.py
# 方法：_compute_reward()
# 行号：402-425

# ========== 无人机-障碍物避障惩罚 ==========

safe_distance = self.config.get("avoid_safe_distance", 0.05)       # 安全距离阈值 d_th
avoid_sigma = self.config.get("avoid_penalty_sigma", 0.02)         # 平滑尺度 σ
obs_avoid_weight = self.config.get("obs_avoid_weight", 0.5)        # 权重 w_avoid

# 计算每个环境最近的无人机到最近的障碍物的"安全余量"
drone_obstacle = self.min_drone_obstacle_dist.min(dim=1).values - self.drone_radius - self.obstacle_r
# drone_obstacle = d_min - r_drone - r_obstacle = d_safe (安全余量)

# 构造softplus的输入
x = (safe_distance - drone_obstacle) / avoid_sigma
# x = (d_th - d_safe) / σ = (0.05 - d_safe) / 0.02

# 使用PyTorch的softplus函数
drone_obstacle_reward = -obs_avoid_weight * F.softplus((safe_distance - drone_obstacle) / avoid_sigma)
# R_obs = -w_avoid × softplus(x) = -0.5 × softplus(x)

reward += drone_obstacle_reward

# ========== 无人机-无人机避障惩罚 ==========

drone_avoid_weight = self.config.get("drone_avoid_weight", 5.0)

drone_drone_dist = self.min_drone_drone_dist  # 无人机间最小间距（已减去半径）

drone_drone_dist_reward = -drone_avoid_weight * F.softplus((safe_distance - drone_drone_dist) / avoid_sigma)
# R_d2d = -5.0 × softplus(x)

reward += drone_drone_dist_reward
```

### 4.2 Softplus 函数

```python
import torch.nn.functional as F

# PyTorch 实现
# 输入：张量 x
# 输出：log(1 + exp(x))

# 数学定义
def softplus_manual(x):
    return torch.log(1 + torch.exp(x))

# PyTorch 官方（数值更稳定）
softplus_val = F.softplus(x)

# 特性：
# • 连续平滑的阶跃函数
# • softplus(-∞) → 0
# • softplus(0) = ln(2) ≈ 0.693
# • softplus(+∞) → x
```

---

## 5. 碰撞检测逻辑

### 5.1 多重碰撞检测

```python
# 文件：src/envs/env.py
# 方法：_check_done()
# 行号：560-630

done = torch.zeros(B, dtype=torch.bool, device=self.device)

# ========== 检测1：负载与障碍物碰撞 ==========
collision_threshold_payload = self.r_payload + self.obstacle_r + self.collision_tolerance
# = 0.25 + 0.65 + 0.01 = 0.91 m
done |= (self.payload_obstacle_min_dist < collision_threshold_payload)

# ========== 检测2：无人机与障碍物碰撞 ==========
collision_threshold_drone = self.drone_radius + self.obstacle_r + self.collision_tolerance
# = 0.15 + 0.65 + 0.01 = 0.81 m
done |= (self.min_drone_obstacle_dist < collision_threshold_drone).any(dim=1)

# ========== 检测3：无人机与无人机碰撞 ==========
collision_threshold_d2d = 2.5 * self.drone_radius + self.collision_tolerance
# = 2.5 × 0.15 + 0.01 = 0.39 m
collision = dist_masked < collision_threshold_d2d
done |= collision.any(dim=(1, 2))

# ========== 检测4：绳子-绳子碰撞 ==========
min_rope_rope_dist = self._compute_min_rope_rope_distance()  # (B,)
done |= (min_rope_rope_dist < self.rope_collision_threshold)

# ========== 检测5：绳子拉力超限 ==========
done |= ((self.cable.T > self.t_max) | (self.cable.T < 0.0)).any(dim=1)

# ========== 检测6：超速 ==========
load_velocity = torch.norm(self.payload.state[:, 3:6], dim=1)
done |= (load_velocity > 3.5)  # m/s

# ========== 检测7：时间终止 ==========
done |= (self.current_point_indices >= len(self.ref_traj['Ref_xl']) - 1)

# ========== 检测8：偏离轨迹过远 ==========
pos_error_all_min = pos_error_all.min(dim=1).values
done |= (pos_error_all_min > 0.2)  # 与最近轨迹点距离 > 0.2 m
```

---

## 6. 数值计算示例

### 6.1 Python代码演示

```python
import torch
import torch.nn.functional as F

# 参数设置
DRONE_RADIUS = 0.15
OBSTACLE_R = 0.65
SAFE_THRESHOLD = 0.05
AVOID_SIGMA = 0.02
OBS_WEIGHT = 0.5

# 假设三个环境的情况
d_min = torch.tensor([2.0, 0.95, 0.85])  # 无人机到障碍物中心距离

# 第一步：计算安全余量
d_safe = d_min - DRONE_RADIUS - OBSTACLE_R
print("安全余量 d_safe:", d_safe)
# 输出: tensor([1.2000, 0.1500, 0.0500])

# 第二步：计算softplus输入
x = (SAFE_THRESHOLD - d_safe) / AVOID_SIGMA
print("softplus 输入 x:", x)
# 输出: tensor([-57.5000,  -5.0000,   0.0000])

# 第三步：计算softplus值
softplus_vals = F.softplus(x)
print("softplus 值:", softplus_vals)
# 输出: tensor([0.0000, 0.0067, 0.6931])

# 第四步：计算惩罚奖励
reward = -OBS_WEIGHT * softplus_vals
print("惩罚奖励:", reward)
# 输出: tensor([-0.0000, -0.0034, -0.3466])

# 解释：
# 环境1 (d_min=2.0m)：非常远，无惩罚 → 0
# 环境2 (d_min=0.95m)：逐渐接近，轻微惩罚 → -0.0034
# 环境3 (d_min=0.85m)：非常接近，中等惩罚 → -0.3466
```

### 6.2 分步骤详细计算

```
环境情况1：d_min = 2.0 m（距离很远）
─────────────────────────────
1. d_safe = 2.0 - 0.15 - 0.65 = 1.20 m
2. x = (0.05 - 1.20) / 0.02 = -57.5
3. softplus(-57.5) ≈ e^(-57.5) ≈ 0.0000010
4. R = -0.5 × 0.0000010 ≈ 0.0000
→ 解释：非常安全，几乎无惩罚

环境情况2：d_min = 0.95 m（警告区）
─────────────────────────────
1. d_safe = 0.95 - 0.15 - 0.65 = 0.15 m
2. x = (0.05 - 0.15) / 0.02 = -5.0
3. softplus(-5.0) = ln(1 + e^(-5.0)) ≈ 0.0067
4. R = -0.5 × 0.0067 ≈ -0.0034
→ 解释：距离有所接近，开始产生轻微惩罚，促进规避

环境情况3：d_min = 0.85 m（危险区）
─────────────────────────────
1. d_safe = 0.85 - 0.15 - 0.65 = 0.05 m
2. x = (0.05 - 0.05) / 0.02 = 0.0
3. softplus(0.0) = ln(1 + e^0) = ln(2) ≈ 0.6931
4. R = -0.5 × 0.6931 ≈ -0.3466
→ 解释：恰好在安全阈值，产生显著惩罚，强制规避

环境情况4：d_min = 0.75 m（碰撞区）
─────────────────────────────
1. d_safe = 0.75 - 0.15 - 0.65 = -0.05 m
2. x = (0.05 - (-0.05)) / 0.02 = 5.0
3. softplus(5.0) ≈ 5.0067
4. R = -0.5 × 5.0067 ≈ -2.5034
→ 解释：已开始穿入障碍物，产生超大惩罚，但通常 done=True 环境重置
```

---

## 7. 配置修改指南

### 7.1 调整避障灵敏度

```yaml
# 当前配置（env_config.yaml 中添加）
# 使避障更早启动（更激进）
avoid_safe_distance: 0.1        # 从 0.05 增加到 0.1
avoid_penalty_sigma: 0.01       # 从 0.02 减小到 0.01（尖锐化）
obs_avoid_weight: 1.0           # 从 0.5 增加到 1.0（加强惩罚）

# 或者使避障更宽松（更晚启动）
avoid_safe_distance: 0.02
avoid_penalty_sigma: 0.03
obs_avoid_weight: 0.2
```

**效果对比：**
```
参数1（激进避障）：
  • 避障启动距离：远 (>1.2m)
  • 惩罚斜率：陡峭
  • 结果：无人机离障碍物很远，但可能导致轨迹偏差大

参数2（当前）：
  • 避障启动距离：中 (>1.0m)
  • 惩罚斜率：中等
  • 结果：平衡性好，既避免碰撞又保持轨迹

参数3（宽松避障）：
  • 避障启动距离：近 (<0.9m)
  • 惩罚斜率：平缓
  • 结果：无人机可以更贴近障碍物，但碰撞风险增加
```

### 7.2 权重比例调整

```python
# 在代码中修改权重比例
# 当前：目标躲避无人机碰撞 (优先级: 无人机-无人机 >> 无人机-障碍物)

obs_avoid_weight = 0.5      # 无人机-障碍物
drone_avoid_weight = 5.0    # 无人机-无人机
# 比例：1:10

# 修改为更平衡
obs_avoid_weight = 1.0      # 提高无人机-障碍物权重
drone_avoid_weight = 2.0    # 降低无人机-无人机权重
# 新比例：1:2

# 或者优先躲避环境障碍物
obs_avoid_weight = 3.0
drone_avoid_weight = 1.0
# 新比例：3:1
```

---

## 8. 调试技巧

### 8.1 打印调试信息

```python
# 在 _compute_reward() 方法中添加
print(f"Min obstacle distance: {self.min_drone_obstacle_dist_scalar.min().item():.3f} m")
print(f"Safe distance margin: {(self.min_drone_obstacle_dist_scalar.min().item() - self.drone_radius - self.obstacle_r):.3f} m")
print(f"Obstacle reward: {drone_obstacle_reward.mean().item():.4f}")
print(f"Drone-drone reward: {drone_drone_dist_reward.mean().item():.4f}")

# 在 _check_done() 方法中添加
if done.any():
    print(f"Done mask: {done}")
    print(f"Collision with obstacle: {(self.min_drone_obstacle_dist_scalar < (self.drone_radius + self.obstacle_r + self.collision_tolerance)).any()}")
    print(f"Collision between drones: {collision.any()}")
```

### 8.2 可视化距离与奖励

```python
# 参考：visualize_obstacle_reward.py 脚本
import matplotlib.pyplot as plt
import numpy as np

# 生成距离序列
d_min_vals = np.linspace(0.3, 3.0, 100)
d_safe_vals = d_min_vals - 0.8
rewards = []

for d_safe in d_safe_vals:
    x = (0.05 - d_safe) / 0.02
    softplus = np.log(1 + np.exp(np.clip(x, -100, 100)))
    reward = -0.5 * softplus
    rewards.append(reward)

# 绘制
plt.plot(d_min_vals, rewards, linewidth=2)
plt.xlabel('Distance to obstacle center (m)')
plt.ylabel('Reward')
plt.title('Obstacle Avoidance Reward Function')
plt.grid()
plt.show()
```

---

## 参考文献

- **Softplus函数**：平滑ReLU函数，广泛用于避障约束
- **惩罚权重设计**：基于安全优先级（无人机间碰撞 > 环境碰撞）
- **批量计算**：PyTorch张量化计算，支持4096并行环境
