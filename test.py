import numpy as np


def compute_shadow(alpha_s, gamma_s):
    """
    计算塔挡矩形在水平地面上的投影（影子区域）

    参数:
    alpha_s : float - 太阳的俯仰角（高度角），单位为度
    gamma_s : float - 太阳的方位角，单位为度
    """
    # 计算cot(alpha_s)，使用度数表示
    cot_alpha_s = 1 / np.tan(np.radians(alpha_s))  # 仍然需要转换为弧度计算tan

    # 计算影子的起点和终点（影响影长的距离）
    d_start = 0 * cot_alpha_s  # 从太阳垂直落地
    d_end = 88 * cot_alpha_s  # 按照给定的太阳高度差，假设高度差为88米

    # 影子的“影长方向”单位向量 (太阳入射方向的投影)
    g = np.array([np.sin(np.radians(gamma_s)), np.cos(np.radians(gamma_s)), 0])  # 在地面上的投影方向

    # 影子的“影宽方向”单位向量 (与 g 正交的方向)
    h = np.array([np.cos(np.radians(gamma_s)), -np.sin(np.radians(gamma_s)), 0])  # 正交方向

    # 影子的起始点和结束点
    p_start = np.array([0, 0, 0]) + d_start * g
    p_end = np.array([0, 0, 0]) + d_end * g

    # 计算影子的四个角点
    C1 = p_start + 4 * h
    C2 = p_start - 4 * h
    C3 = p_end + 4 * h
    C4 = p_end - 4 * h

    shadow_corners = np.array([C1, C2, C3, C4])

    return shadow_corners







# 示例：假设塔挡矩形的四个角点
shadow_corners = np.array([
    [0, 0],  # C1
    [5, 0],  # C2
    [5, 5],  # C3
    [0, 5]  # C4
])

# 测试点 (x, y)
test_point = np.array([3, 3])  # 你可以改变这个点来测试不同的情况

# 判断点是否在影子区域内
is_in_shadow = is_point_in_shadow(test_point, shadow_corners)

if is_in_shadow:
    print(f"点 {test_point} 在影子区域内")
else:
    print(f"点 {test_point} 不在影子区域内")
