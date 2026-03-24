"""
可视化分析：无人机与障碍物距离 vs 惩罚奖励的关系

该脚本生成多个图表，直观展示系统中距离与惩罚的对应关系
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import torch
import torch.nn.functional as F

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# ============= 参数设置 =============
DRONE_RADIUS = 0.15  # m
OBSTACLE_R = 0.65    # m
SAFE_DISTANCE_THRESHOLD = 0.05  # m
AVOID_SIGMA = 0.02   # m
OBS_AVOID_WEIGHT = 0.5
DRONE_AVOID_WEIGHT = 5.0
COLLISION_TOLERANCE = 0.01  # m

# ============= 辅助函数 =============

def compute_safe_distance(d_min):
    """计算安全余量"""
    return d_min - DRONE_RADIUS - OBSTACLE_R

def compute_obstacle_reward(d_safe):
    """计算无人机-障碍物惩罚"""
    d_min_equivalent = d_safe + DRONE_RADIUS + OBSTACLE_R
    x = (SAFE_DISTANCE_THRESHOLD - d_safe) / AVOID_SIGMA
    x_tensor = torch.tensor([x], dtype=torch.float32)
    softplus_val = F.softplus(x_tensor).numpy()[0]
    reward = -OBS_AVOID_WEIGHT * softplus_val
    return reward

def compute_drone_drone_reward(d_sep):
    """计算无人机-无人机惩罚"""
    x = (SAFE_DISTANCE_THRESHOLD - d_sep) / AVOID_SIGMA
    x_tensor = torch.tensor([x], dtype=torch.float32)
    softplus_val = F.softplus(x_tensor).numpy()[0]
    reward = -DRONE_AVOID_WEIGHT * softplus_val
    return reward

# ============= 数据生成 =============

# 1. 无人机到障碍物的距离
d_min_values = np.linspace(0.3, 3.0, 500)
d_safe_values = compute_safe_distance(d_min_values)
obs_rewards = np.array([compute_obstacle_reward(d) for d in d_safe_values])

# 2. 无人机间距离
d_sep_values = np.linspace(-0.1, 0.5, 500)
d2d_rewards = np.array([compute_drone_drone_reward(d) for d in d_sep_values])

# 3. 碰撞临界点
collision_threshold_d_min = DRONE_RADIUS + OBSTACLE_R + COLLISION_TOLERANCE  # 0.81 m
collision_threshold_d_safe = compute_safe_distance(collision_threshold_d_min)  # 0.01 m

# 4. 详细案例数据
case_d_min = np.array([5.0, 2.0, 1.2, 1.0, 0.95, 0.85, 0.80, 0.75, 0.70, 0.65, 0.50])
case_d_safe = compute_safe_distance(case_d_min)
case_rewards = np.array([compute_obstacle_reward(d) for d in case_d_safe])

# ============= 绘图 =============

fig = plt.figure(figsize=(16, 12))

# --- 图1: 无人机到障碍物距离 vs 惩罚 ---
ax1 = plt.subplot(2, 3, 1)
ax1.plot(d_min_values, obs_rewards, 'b-', linewidth=2.5, label='惩罚值')
ax1.axvline(collision_threshold_d_min, color='r', linestyle='--', linewidth=2, label=f'碰撞阈值 ({collision_threshold_d_min:.2f}m)')
ax1.axvline(collision_threshold_d_min + 0.2, color='orange', linestyle=':', linewidth=2, label=f'危险区开始 ({collision_threshold_d_min+0.2:.2f}m)')
ax1.axvline(collision_threshold_d_min + 0.3, color='yellow', linestyle='-.', linewidth=2, label=f'警告区开始 ({collision_threshold_d_min+0.3:.2f}m)')
ax1.axhline(0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
ax1.fill_between(d_min_values, obs_rewards, 0, where=(d_min_values < collision_threshold_d_min + 0.2), 
                  alpha=0.2, color='red', label='危险区')
ax1.set_xlabel('无人机中心到障碍物中心距离 $d_{min}$ (m)', fontsize=11)
ax1.set_ylabel('惩罚奖励值', fontsize=11)
ax1.set_title('(1) 无人机-障碍物距离 vs 惩罚', fontsize=12, fontweight='bold')
ax1.legend(loc='upper right', fontsize=9)
ax1.grid(True, alpha=0.3)
ax1.set_ylim(-0.15, 0.05)

# --- 图2: 安全余量 vs 惩罚 ---
ax2 = plt.subplot(2, 3, 2)
ax2.plot(d_safe_values, obs_rewards, 'g-', linewidth=2.5)
ax2.axvline(0, color='r', linestyle='--', linewidth=2, label='安全余量 = 0（碰撞）')
ax2.axvline(SAFE_DISTANCE_THRESHOLD, color='orange', linestyle=':', linewidth=2, label=f'安全阈值 ({SAFE_DISTANCE_THRESHOLD}m)')
ax2.axhline(0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
ax2.fill_between(d_safe_values, obs_rewards, 0, where=(d_safe_values < 0.15), 
                  alpha=0.2, color='red', label='强惩罚区')
ax2.set_xlabel('安全余量 $d_{safe}$ (m)', fontsize=11)
ax2.set_ylabel('惩罚奖励值', fontsize=11)
ax2.set_title('(2) 安全余量 vs 惩罚', fontsize=12, fontweight='bold')
ax2.legend(loc='upper right', fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.set_ylim(-0.15, 0.05)

# --- 图3: 无人机间距离 vs 惩罚对比 ---
ax3 = plt.subplot(2, 3, 3)
ax3_twin = ax3.twinx()
ax3.plot(d_sep_values, d2d_rewards, 'r-', linewidth=2.5, label='无人机-无人机惩罚')
obs_rewards_sep = np.array([compute_obstacle_reward(d) for d in d_sep_values])
ax3_twin.plot(d_sep_values, obs_rewards_sep, 'b--', linewidth=2.5, label='无人机-障碍物惩罚')
ax3.axvline(0, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
ax3.set_xlabel('安全余量 $d_{sep}$ (m)', fontsize=11)
ax3.set_ylabel('无人机-无人机惩罚值', fontsize=11, color='r')
ax3_twin.set_ylabel('无人机-障碍物惩罚值', fontsize=11, color='b')
ax3.set_title('(3) 权重对比 (权重比 1:10)', fontsize=12, fontweight='bold')
ax3.tick_params(axis='y', labelcolor='r')
ax3_twin.tick_params(axis='y', labelcolor='b')
ax3.grid(True, alpha=0.3)
ax3.legend(loc='upper left', fontsize=9)
ax3_twin.legend(loc='upper right', fontsize=9)

# --- 图4: 详细数值案例 ---
ax4 = plt.subplot(2, 3, 4)
colors = []
for d_min_i in case_d_min:
    if d_min_i < collision_threshold_d_min:
        colors.append('red')
    elif d_min_i < collision_threshold_d_min + 0.2:
        colors.append('orange')
    elif d_min_i < collision_threshold_d_min + 0.3:
        colors.append('yellow')
    else:
        colors.append('green')

bars = ax4.bar(range(len(case_d_min)), case_rewards, color=colors, alpha=0.7, edgecolor='black')
ax4.set_xticks(range(len(case_d_min)))
ax4.set_xticklabels([f'{d:.2f}' for d in case_d_min], rotation=45, ha='right')
ax4.set_xlabel('$d_{min}$ (m)', fontsize=11)
ax4.set_ylabel('惩罚奖励值', fontsize=11)
ax4.set_title('(4) 详细案例数值', fontsize=12, fontweight='bold')
ax4.axhline(0, color='k', linestyle='-', linewidth=0.5)
ax4.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for i, (d, r) in enumerate(zip(case_d_min, case_rewards)):
    ax4.text(i, r-0.01, f'{r:.3f}', ha='center', va='top', fontsize=8)

# --- 图5: Softplus 函数解析 ---
ax5 = plt.subplot(2, 3, 5)
x_vals = np.linspace(-10, 5, 500)
softplus_vals = np.log(1 + np.exp(np.clip(x_vals, -100, 100)))
# 使用PyTorch计算更准确
x_tensor = torch.tensor(x_vals, dtype=torch.float32)
softplus_torch = F.softplus(x_tensor).numpy()
ax5.plot(x_vals, softplus_torch, 'b-', linewidth=2.5, label='softplus(x) = log(1 + e^x)')
ax5.axhline(np.log(2), color='r', linestyle='--', linewidth=1.5, label=f'ln(2) ≈ 0.693 (x=0处)')
ax5.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
ax5.set_xlabel('输入 x', fontsize=11)
ax5.set_ylabel('softplus(x)', fontsize=11)
ax5.set_title('(5) Softplus 平滑函数特性', fontsize=12, fontweight='bold')
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3)
ax5.set_xlim(-10, 5)
ax5.set_ylim(0, 5)

# --- 图6: 距离区间分类 ---
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')

# 创建距离区间的可视化
regions = [
    ('安全区', 2.0, 3.0, 'green', '> 1.2 m安全余量\n非常安全'),
    ('警告区', 1.0, 2.0, 'yellow', '0.2~1.2 m安全余量\n需要关注'),
    ('危险区', 0.81, 1.0, 'orange', '0.01~0.2 m安全余量\n立即规避'),
    ('碰撞区', 0.3, 0.81, 'red', '< 0.01 m安全余量\n已发生碰撞'),
]

y_start = 0.9
for i, (name, d_min_l, d_min_h, color, desc) in enumerate(regions):
    y_pos = y_start - i * 0.22
    
    # 绘制色块
    rect = plt.Rectangle((0.05, y_pos - 0.08), 0.9, 0.15, 
                         facecolor=color, alpha=0.5, edgecolor=color, linewidth=2)
    ax6.add_patch(rect)
    
    # 文本信息
    ax6.text(0.08, y_pos + 0.02, f'{name}', fontsize=11, fontweight='bold', va='top')
    ax6.text(0.08, y_pos - 0.02, f'$d_{{min}}$: {d_min_l:.2f}~{d_min_h:.2f} m', 
            fontsize=9, va='top', family='monospace')
    ax6.text(0.08, y_pos - 0.06, desc, fontsize=9, va='top', style='italic', color='darkblue')

ax6.set_xlim(0, 1)
ax6.set_ylim(0, 1)
ax6.set_title('(6) 距离区间分类', fontsize=12, fontweight='bold', loc='left', pad=10)

plt.suptitle('多无人机系统：障碍物距离与奖励惩罚关系分析', 
            fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.99])

# 保存图表
output_path = 'obstacle_reward_visualization.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"✓ 图表已保存: {output_path}")

plt.show()

# ============= 打印详细数值表格 =============

print("\n" + "="*120)
print("详细数值对照表：距离 vs 惩罚")
print("="*120)
print(f"{'$d_{{min}}$ (m)':<15} | {'$d_{{safe}}$ (m)':<15} | {'x = (0.05-d_safe)/0.02':<25} | {'softplus(x)':<15} | {'惩罚值':<15} | {'状态':<15}")
print("-"*120)

for d_min, d_safe, reward in zip(case_d_min, case_d_safe, case_rewards):
    x = (SAFE_DISTANCE_THRESHOLD - d_safe) / AVOID_SIGMA
    softplus_val = -reward / OBS_AVOID_WEIGHT
    
    if d_min < collision_threshold_d_min:
        status = "碰撞❌"
    elif d_min < collision_threshold_d_min + 0.2:
        status = "危险⚠️"
    elif d_min < collision_threshold_d_min + 0.3:
        status = "警告🟡"
    else:
        status = "安全✅"
    
    print(f"{d_min:<15.2f} | {d_safe:<15.2f} | {x:<25.2f} | {softplus_val:<15.4f} | {reward:<15.4f} | {status:<15}")

print("="*120)

# ============= 参数总结 =============
print("\n参数配置总结:")
print("-" * 60)
print(f"• 无人机半径: {DRONE_RADIUS} m")
print(f"• 障碍物半径: {OBSTACLE_R} m")
print(f"• 碰撞中心距: {DRONE_RADIUS + OBSTACLE_R} m")
print(f"• 碰撞容忍度: {COLLISION_TOLERANCE} m")
print(f"• 碰撞判断阈值: {collision_threshold_d_min:.3f} m")
print(f"\n• 安全距离阈值: {SAFE_DISTANCE_THRESHOLD} m")
print(f"• 平滑函数尺度σ: {AVOID_SIGMA} m")
print(f"• 无人机-障碍物权重: {OBS_AVOID_WEIGHT}")
print(f"• 无人机-无人机权重: {DRONE_AVOID_WEIGHT}")
print(f"• 权重比例: 1 : {DRONE_AVOID_WEIGHT/OBS_AVOID_WEIGHT}")
print("-" * 60)
