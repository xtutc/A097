from numpy import sin, cos
import numpy as np

rng = np.random.default_rng()

# 全局参量
r_t = 3.5  # 定日镜场的半径


def mirror_to_ground(alpha, gamma):
    """计算从镜面到地面坐标系到转换矩阵"""
    T = np.array([[cos(gamma), sin(gamma) * sin(alpha), -sin(gamma) * cos(alpha)],
                  [-sin(alpha), cos(gamma) * sin(alpha), -cos(gamma) * cos(alpha)],
                  [0, cos(alpha), sin(alpha)]])
    return T


def cal_out(alpha_s, gamma_s, alpha_t, gamma_t):
    """计算入射光线在地面坐标系的单位向量"""
    e_in_shift_mirror = np.array([-sin(alpha_t) * sin(gamma_t), -sin(alpha_t) * cos(gamma_t), -cos(alpha_t)]).T
    conversion = mirror_to_ground(alpha_s, gamma_s)
    e_in_shift_ground = conversion @ e_in_shift_mirror
    return e_in_shift_ground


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


def judge_accepted(e_out_ground, l_t, h_t, pos_b, bottom, high, alpha_m_one, gamma_m_one, r_t=r_t):
    """
    反射线 r(s)=P0+s*e_out 与圆柱接收器（半径 r_t，高度 l_t，中心高 h_t）判交
    在镜面上随机取反射点 P0（局部→地面），检查与侧壁/端盖的向前交点是否落在高度/半径内
    """
    # 随机反射点（镜面局部 → 地面）
    x = rng.uniform(-bottom / 2.0, bottom / 2.0)
    y = rng.uniform(-high / 2.0, high / 2.0)
    P0 = (mirror_to_ground(alpha_m_one, gamma_m_one) @ np.array([x, y, 0.0])) + pos_b

    ex, ey, ez = e_out_ground
    x0, y0, z0 = P0
    A = ex * ex + ey * ey
    B = 2.0 * (x0 * ex + y0 * ey)
    C = x0 * x0 + y0 * y0 - r_t * r_t

    eps = 1e-12
    s_candidates = []

    # 侧壁
    if A > eps:
        disc = B * B - 4.0 * A * C
        if disc >= 0.0:
            sd = np.sqrt(disc)
            s1 = (-B - sd) / (2.0 * A)
            s2 = (-B + sd) / (2.0 * A)
            if s1 > 0: s_candidates.append(s1)
            if s2 > 0: s_candidates.append(s2)

    # 顶/底端盖
    z_min = h_t - 0.5 * l_t
    z_max = h_t + 0.5 * l_t
    if abs(ez) > eps:
        s_top = (z_max - z0) / ez
        s_bot = (z_min - z0) / ez
        if s_top > 0:
            xt, yt = x0 + s_top * ex, y0 + s_top * ey
            if xt * xt + yt * yt <= r_t * r_t + 1e-9:
                s_candidates.append(s_top)
        if s_bot > 0:
            xb, yb = x0 + s_bot * ex, y0 + s_bot * ey
            if xb * xb + yb * yb <= r_t * r_t + 1e-9:
                s_candidates.append(s_bot)

    if not s_candidates:
        return False

    # 侧壁交点需检查 z 范围（端盖已检查半径）
    for s in s_candidates:
        z_hit = z0 + s * ez
        if z_min - 1e-9 <= z_hit <= z_max + 1e-9:
            return True
    return False


