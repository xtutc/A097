import numpy as np
from numpy import tan, sin, cos
from cal_trunc import mirror_to_ground
from intersect_line_plane_symmetric import intersect_line_plane_symmetric

rng = np.random.default_rng()


def compute_shadow(alpha_s, gamma_s):
    """
    计算塔挡矩形在水平地面上的投影（影子区域）

    参数:
    alpha_s : float - 太阳的俯仰角（高度角），单位为度
    gamma_s : float - 太阳的方位角，单位为度
    """
    # 计算影子的起点和终点（影响影长的距离）
    d_start = 0 * 1 / tan(alpha_s)  # 从太阳垂直落地
    d_end = 88 * 1 / tan(alpha_s)  # 按照给定的太阳高度差，假设高度差为88米

    # 影子的“影长方向”单位向量 (太阳入射方向的投影) & 影子的“影宽方向”单位向量 (与 g 正交的方向)
    g = np.array([np.sin(gamma_s), np.cos(gamma_s), 0])  # 在地面上的投影方向
    h = np.array([np.cos(gamma_s), -np.sin(gamma_s), 0])  # 正交方向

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


def cross_product(v1, v2):
    """
    计算两个向量的叉积
    返回结果是一个三维向量，但我们只关心z分量
    """
    return np.cross(v1, v2)


def is_point_in_shadow(point, alpha_s, gamma_s):
    """
    判断一个点是否在塔挡矩形（影子区域）内

    参数:
    point : numpy数组，待判断的点 (x, y)
    shadow_corners : ndarray - 塔挡矩形的四个角点 (C1, C2, C3, C4)

    返回:
    bool - 点是否在影子区域内
    """
    # 提取矩形的四个角点
    shadow_corners = compute_shadow(alpha_s, gamma_s)
    C1, C2, C3, C4 = shadow_corners

    # 计算边的向量（扩展为三维向量，z=0）
    edge1 = np.array([C2[0] - C1[0], C2[1] - C1[1], 0])
    edge2 = np.array([C3[0] - C2[0], C3[1] - C2[1], 0])
    edge3 = np.array([C4[0] - C3[0], C4[1] - C3[1], 0])
    edge4 = np.array([C1[0] - C4[0], C1[1] - C4[1], 0])

    # 计算点到边的向量（扩展为三维向量，z=0）
    vector1 = np.array([point[0] - C1[0], point[1] - C1[1], 0])
    vector2 = np.array([point[0] - C2[0], point[1] - C2[1], 0])
    vector3 = np.array([point[0] - C3[0], point[1] - C3[1], 0])
    vector4 = np.array([point[0] - C4[0], point[1] - C4[1], 0])

    # 计算叉积并获取z分量（因为是在2D平面上计算的）
    cross1 = cross_product(edge1, vector1)
    cross2 = cross_product(edge2, vector2)
    cross3 = cross_product(edge3, vector3)
    cross4 = cross_product(edge4, vector4)

    # 提取z分量（即叉积的z轴分量）
    cross1_z = cross1[2]
    cross2_z = cross2[2]
    cross3_z = cross3[2]
    cross4_z = cross4[2]

    # 判断点是否在矩形内：所有的叉积z分量应该是同一方向（即符号相同）
    if (cross1_z >= 0 and cross2_z >= 0 and cross3_z >= 0 and cross4_z >= 0) or \
            (cross1_z <= 0 and cross2_z <= 0 and cross3_z <= 0 and cross4_z <= 0):
        return True  # 点在矩形内
    else:
        return False  # 点不在矩形内


def cal_eta_sb_1(alpha_s, gamma_s, pos):
    shadow_corners = compute_shadow(alpha_s, gamma_s)
    if is_point_in_shadow(pos, shadow_corners):
        eta_sb = 0
    else:
        eta_sb = 1
    return eta_sb


# l镜面宽度，omega镜面高度
def cal_v_b(pos_b, bottom, high, alpha_m, gamma_m):
    """
    将定日镜A的镜面坐标转换到镜面坐标系下
    - alpha_m ,gamma_m定日镜的俯仰角和方位角
    - pos_b 定日镜中心在镜场坐标系下的坐标
    - bottom ,high定日镜的底和高
    """
    x = rng.uniform(-bottom / 2, bottom / 2)
    y = rng.uniform(-high / 2, high / 2)
    m_b = np.array([x, y, 0])
    m_b.reshape(3, -1)
    conversion = mirror_to_ground(alpha_m, gamma_m)
    v_b = conversion @ m_b + pos_b
    return v_b.reshape(3, 1)


def judge_occlusion(e, pos_b, pos_a, bottom, high, alpha_b, gamma_b, alpha_a, gamma_a, alpha_s, gamma_s):
    """
    将定日镜A的镜场坐标系转换到镜场B坐标系，针对定日镜坐标点A,判断是否被遮挡
    - alpha_s, gamma_s 是太阳入射光线，由于太阳光是锥线，所以需要处理
    """
    v_b = cal_v_b(pos_b, bottom, high, alpha_a, gamma_a)
    conversion = np.array([[cos(gamma_b), -sin(gamma_b), 0],
                           [sin(alpha_b) * sin(gamma_b), sin(alpha_b) * cos(gamma_b), cos(gamma_b)],
                           [-cos(alpha_b) * sin(gamma_b), -cos(alpha_b) * cos(gamma_b), sin(gamma_b)]])
    t_b_ground = intersect_line_plane_symmetric(v_b, alpha_s, gamma_s, e, pos_a)
    t_b_mirror = conversion @ (t_b_ground - pos_b)
    x = float(t_b_mirror[0, 0])
    y = float(t_b_mirror[1, 0])
    if -bottom / 2 <= x <= bottom / 2 and -high / 2 <= y <= high / 2:
        return True
    else:
        return False
