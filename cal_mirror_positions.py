import numpy as np
from numpy import sin, cos

from cal_trunc import mirror_to_ground


def cal_mirror_positions(alpha_s, gamma_s, h_t, pos):
    e_in = np.array([-cos(alpha_s) * sin(gamma_s), -cos(gamma_s) * cos(gamma_s), -sin(alpha_s)])
    e_out_unnormalized = np.array([-pos[0], -pos[1], -pos[2] + h_t])
    e_out = e_out_unnormalized / np.linalg.norm(e_out_unnormalized)
    e_unnormalized = e_out - e_in
    e = e_unnormalized / np.linalg.norm(e_unnormalized)
    return e
