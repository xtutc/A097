import numpy as np


def cal_d(pos, h_t):
    """计算集热器中心与定日镜中心之间的距离"""
    pos[2] = pos[2] - h_t
    d = np.linalg.norm(pos)
    return d


def cal_eta_at(d):
    """计算大气透射率"""
    if d <= 1000:
        eta_at = 0.99321 - 0.0001176 * d + 1.97 * 10 ** -8 * d ** 2
    else:
        eta_at = 1  # 不清楚是否为1，先计算后面检验
    return eta_at
