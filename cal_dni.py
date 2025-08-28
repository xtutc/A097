import numpy as np


def cal_dni(h, alpha_s):
    a = 0.4237 - 0.00821 * (6 - h) ** 2
    b = 0.5055 + 0.00595 * (6.5 - h) ** 2
    c = 0.2711 + 0.01858 * (2.5 - h) ** 2
    dni = 1.366 * (a + b * np.exp(-c / np.sin(alpha_s)))
    return dni
