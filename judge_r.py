import numpy as np


def is_r_dis(point_xy: np.ndarray, min_dist: float = 100.0, tower_xy: np.ndarray = np.array([0.0, 0.0])) -> bool:
    """
    镜心是否距离塔 >= min_dist
    True  表示满足距离约束（合法）
    False 表示不满足
    """
    return np.linalg.norm(point_xy - tower_xy) >= min_dist


def is_valid_pos(pos_xy: np.ndarray, min_clearance: float) -> bool:
    """
    镜心之间两两间距是否都 >= min_clearance
    True  表示整体布局合法
    False 表示有冲突
    """
    n = pos_xy.shape[0]
    for i in range(1, n):
        dists = np.linalg.norm(pos_xy[:i] - pos_xy[i], axis=1)
        if np.any(dists < min_clearance):
            return False
    return True
