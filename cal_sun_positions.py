from numpy import sin, cos, asin, pi

phi = 39.4 / 180  # 纬度


def cal_alpha_s(delta, omega):
    """计算太阳高度角"""
    alpha_s = asin(cos(delta) * cos(phi) * cos(omega) + sin(delta) * sin(phi))
    return alpha_s


def cal_delta(d):
    """计算太阳赤纬"""
    delta = sin(2 * pi * d / 365) * sin(2 * pi * 23.45 / 360)
    return delta


def cal_omega(t):
    """计算太阳时角"""
    omega = pi / 12 * (t - 12)
    return omega


def cal_gamma_s(delta, alpha_s):
    """计算太阳方位角"""
    gamma_s = (sin(delta) - sin(alpha_s) * sin(phi)) / (cos(alpha_s) * cos(phi))
    return gamma_s


def cal_sun_positions(d, t):
    """计算太阳高度角和方位角"""
    delta = cal_delta(d)
    omega = cal_omega(t)
    alpha_s = cal_alpha_s(delta, omega)
    gamma_s = cal_gamma_s(delta, alpha_s)
    return alpha_s, gamma_s
