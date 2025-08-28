import numpy as np


def intersect_line_plane_symmetric(v_b, alpha_s, gamma_s, e, pos_a):
    """判断直线与平面是否相交"""
    tol = 1e-12

    # 方向向量 u
    ux = np.cos(alpha_s) * np.sin(gamma_s)
    uy = np.cos(alpha_s) * np.cos(gamma_s)
    uz = np.sin(gamma_s)

    denom = e[0] * ux + e[1] * uy + e[2] * uz
    num = e[0] * (v_b[0] - pos_a[0]) + e[1] * (v_b[1] - pos_a[1]) + e[2] * (v_b[2] - pos_a[2])

    if abs(denom) < tol:
        # 平行：看是否共面
        if abs(num) < tol:
            return "infinite", None, None  # 直线在平面内
        else:
            return "none", None, None  # 平行且不相交

    t = - num / denom
    x = v_b[0] + t * ux
    y = v_b[1] + t * uy
    z = v_b[2] + t * uz
    return np.array([x, y, z]).reshape(3, -1)
