# -*- coding: utf-8 -*-
import pygad
import numpy as np
from numpy import pi

# ========= 你已有的工具（保持原签名） =========
from cal_sun_positions import cal_sun_positions
from cal_eta_at import cal_eta_at, cal_d
from cal_eta_sb import is_point_in_shadow, judge_occlusion
from cal_trunc import judge_accepted
from cal_E import cal_E

rng = np.random.default_rng()

# ========= 固定物理参数 =========
R_FIELD_MIN, R_FIELD_MAX = 100.0, 350.0  # 镜场外环与内环 (m)
TOWER_MIN_DIST = 100.0  # 镜心距塔最小距离 (m)
ETA_REF = 0.92  # 镜面反射率
H_T = 84.0  # 接收器中心高 (m)
L_T = 8.0  # 接收器高度 (m)
THRESHOLD_KWH = 60.0  # 年能量阈值 (kWh)
THETA_SUN = 4.65e-3  # 太阳角半径（弧度）


# ========= 同心圆参数化布局 =========
# 染色体编码：
# [tower_shift_y, bottom, high, install_h, n_rings, n_per_ring, r0, dr, ang_offset]

def repair_and_decode(solution):
    (tower_shift_y,
     bottom, high, install_h,
     n_rings, n_per_ring,
     r0, dr, ang_offset) = solution

    tower_shift_y = float(np.clip(tower_shift_y, -R_FIELD_MAX, R_FIELD_MAX))
    bottom = float(np.clip(bottom, 2.0, 8.0))
    high = float(np.clip(high, 2.0, 8.0))
    install_h_min = max(2.0, high / 2.0 + 1e-6)
    install_h = float(np.clip(install_h, install_h_min, 6.0))

    n_rings = int(np.clip(np.rint(n_rings), 1, 12))
    n_per_ring = int(np.clip(np.rint(n_per_ring), 6, 120))

    r0_min = max(R_FIELD_MIN, TOWER_MIN_DIST)
    r0_max = R_FIELD_MAX - 1.0
    r0 = float(np.clip(r0, r0_min, r0_max))

    min_dr = bottom + 5.0
    dr = float(np.clip(dr, min_dr, 50.0))

    ang_offset = float(np.mod(ang_offset, 2.0 * np.pi))

    r_last = r0 + (n_rings - 1) * dr
    if r_last > R_FIELD_MAX:
        if n_rings > 1:
            dr = (R_FIELD_MAX - r0) / (n_rings - 1)
            dr = max(dr, min_dr)
        else:
            r0 = min(r0, R_FIELD_MAX)

    return dict(
        tower_shift_y=tower_shift_y,
        bottom=bottom, high=high, install_h=install_h,
        n_rings=n_rings, n_per_ring=n_per_ring,
        r0=r0, dr=dr, ang_offset=ang_offset
    )


def generate_layout(params):
    """由同心圆参数生成镜心坐标 (N,3) 与塔坐标 (2,)"""
    tower_xy = np.array([0.0, params['tower_shift_y']], dtype=float)
    centers = []
    for ring in range(params['n_rings']):
        r = params['r0'] + ring * params['dr']
        m = params['n_per_ring']
        for j in range(m):
            theta = params['ang_offset'] * ring + (2 * np.pi * j) / m
            x = r * np.cos(theta)
            y = r * np.sin(theta)
            centers.append([x, y, params['install_h']])
    centers = np.array(centers, dtype=float)  # (N,3)

    # 过滤离塔<100 m 或出界（保险）
    keep = []
    for p in centers:
        xy = p[:2]
        if np.linalg.norm(xy - tower_xy) < TOWER_MIN_DIST:
            continue
        r_norm = np.linalg.norm(xy)  # 场中心为0
        if r_norm < R_FIELD_MIN or r_norm > R_FIELD_MAX:
            continue
        keep.append(p)
    centers = np.array(keep, dtype=float) if keep else np.zeros((0, 3))
    return centers, tower_xy


# ========= 工具：围绕给定方向的小锥角采样 =========
def sample_cone_around(u, theta_max, rng):
    u = u / np.linalg.norm(u)
    if abs(u[2]) < 0.99:
        a = np.cross(u, np.array([0.0, 0.0, 1.0]))
    else:
        a = np.cross(u, np.array([0.0, 1.0, 0.0]))
    a = a / np.linalg.norm(a)
    b = np.cross(u, a)
    c = 1.0 - rng.random() * (1.0 - np.cos(theta_max))  # cosθ 均匀
    s = np.sqrt(max(0.0, 1.0 - c * c))
    phi = rng.uniform(0.0, 2.0 * np.pi)
    v = c * u + s * (np.cos(phi) * a + np.sin(phi) * b)
    return v / np.linalg.norm(v)


# ========= 评价函数：把你的物理流水线“搬运”到这里 =========
def simulate_layout(centers_xyz, tower_xy, bottom, high):
    """
    输入：
      - centers_xyz: (N,3) 每面镜的 (x,y,z=install_h)
      - tower_xy:    (2,)  塔平面坐标（本模型塔在 (0, shift_y)）
      - bottom, high: 镜面宽/高（决定单镜面积与几何遮挡判定）
    输出：
      - unit_kwh_per_m2: 年能量 / 场总镜面面积
      - E_field_kwh:     年能量（kWh）
    """
    if centers_xyz.size == 0:
        return 0.0, 0.0

    N = centers_xyz.shape[0]
    data = centers_xyz.copy()  # (N,3), 第三列为安装高度
    # ——如果你的各判定函数默认塔在(0,0)，且接收器在(0,0,H_T)处，
    #   则此处 tower_xy 只作为描述信息，不参与几何位移。
    # ---- 调试输出 ----
    print(f"[simulate_layout] 评估布局: N={N}, bottom={bottom:.2f}, high={high:.2f}")

    # ---- 每月 21 日、5 个时刻
    day_offsets = np.array([306, 337, 0, 31, 61, 92, 122, 153, 184, 214, 245, 275])
    day_times = np.array([9, 10.5, 12, 13.5, 15])

    gamma_s = np.zeros((12, 5))
    alpha_s = np.zeros((12, 5))
    for jj in range(12):
        for kk in range(5):
            alpha_s[jj, kk], gamma_s[jj, kk] = cal_sun_positions(day_offsets[jj], day_times[kk])

    # ---- 法向（半角法）
    e_in = np.zeros((N, 12, 5, 3))
    e = np.zeros((N, 12, 5, 3))
    for i in range(N):
        for jj in range(12):
            for kk in range(5):
                # 镜→日（单位向量）
                e_in[i, jj, kk, :] = np.array([
                    -np.cos(alpha_s[jj, kk]) * np.sin(gamma_s[jj, kk]),
                    -np.cos(alpha_s[jj, kk]) * np.cos(gamma_s[jj, kk]),
                    -np.sin(alpha_s[jj, kk])
                ])
                # 镜→塔心（单位向量，塔心位于 (0,0,H_T)）
                v_to_rec = np.array([
                    -data[i, 0],
                    -data[i, 1],
                    -data[i, 2] + H_T
                ])
                e_to_rec = v_to_rec / np.linalg.norm(v_to_rec)

                n_raw = e_in[i, jj, kk, :] + e_to_rec
                e[i, jj, kk, :] = n_raw / np.linalg.norm(n_raw)

    alpha_m = np.arccos(e[:, :, :, 2])
    gamma_m = np.arctan2(e[:, :, :, 0], e[:, :, :, 1])

    # ---- 大气通射率（按镜子）
    eta_at = np.zeros(N)
    for i in range(N):
        d_air = cal_d(data[i, :], H_T)
        eta_at[i] = cal_eta_at(d_air)

    # ---- 余弦效率
    eta_cos = np.einsum('nijc,nijc->nij', e, e_in)  # (N,12,5)

    # ---- 阴影遮挡效率
    eta_sb = np.zeros((N, 12, 5))
    for i in range(N):
        for jj in range(12):
            for kk in range(5):
                if is_point_in_shadow(data[i, :], alpha_s[jj, kk], gamma_s[jj, kk]):
                    eta_sb[i, jj, kk] = 0.0
                    continue
                nums = 0
                for _ in range(100):
                    q = rng.integers(0, N)
                    if q == i:
                        q = (q + 1) % N
                    if judge_occlusion(e[i, jj, kk, :], data[i, :], data[q, :],
                                       bottom, high,
                                       alpha_m[q, jj, kk], gamma_m[q, jj, kk],
                                       alpha_m[i, jj, kk], gamma_m[i, jj, kk],
                                       alpha_s[jj, kk], gamma_s[jj, kk]):
                        nums += 1
                eta_sb[i, jj, kk] = 1.0 - nums / 100.0

    # ---- 截断效率
    eta_trunc = np.zeros((N, 12, 5))
    for i in range(N):
        for jj in range(12):
            for kk in range(5):
                if is_point_in_shadow(data[i, :], alpha_s[jj, kk], gamma_s[jj, kk]):
                    eta_trunc[i, jj, kk] = 0.0
                    continue
                n_all = 200
                n_rec = 0
                n_sb = 0
                n_vec = e[i, jj, kk, :]
                sun_dir = -e_in[i, jj, kk, :]
                for _ in range(n_all):
                    v_in = sample_cone_around(sun_dir, THETA_SUN, rng)
                    e_out = v_in - 2.0 * np.dot(v_in, n_vec) * n_vec
                    e_out = e_out / np.linalg.norm(e_out)

                    q = rng.integers(0, N - 1)
                    if q >= i:
                        q += 1
                    if judge_occlusion(n_vec, data[i, :], data[q, :],
                                       bottom, high,
                                       alpha_m[q, jj, kk], gamma_m[q, jj, kk],
                                       alpha_m[i, jj, kk], gamma_m[i, jj, kk],
                                       alpha_s[jj, kk], gamma_s[jj, kk]):
                        n_sb += 1
                        continue

                    if judge_accepted(e_out, L_T, H_T, data[i, :],
                                      bottom, high,
                                      alpha_m[i, jj, kk], gamma_m[i, jj, kk]):
                        n_rec += 1

                den = n_all - n_sb
                eta_trunc[i, jj, kk] = (n_rec / den) if den > 0 else 0.0

    # ---- 场平均总效率（12x5）
    eta_cos_safe = np.nan_to_num(eta_cos, nan=0.0, posinf=0.0, neginf=0.0)
    eta_sb_safe = np.nan_to_num(eta_sb, nan=0.0, posinf=0.0, neginf=0.0)
    eta_trunc_safe = np.nan_to_num(eta_trunc, nan=0.0, posinf=0.0, neginf=0.0)

    eta_total = np.zeros((12, 5))
    for jj in range(12):
        for kk in range(5):
            eta_per = ETA_REF * eta_at * eta_cos_safe[:, jj, kk] * eta_sb_safe[:, jj, kk] * eta_trunc_safe[:, jj, kk]
            eta_total[jj, kk] = np.mean(np.clip(eta_per, 0.0, 1.0))

    # ---- 年能量（cal_E 返回 kWh·min → /60 得到 kWh）
    E_raw = cal_E(N, eta_total, alpha_s, bottom, high)
    E_field_kwh = 0.0 if (E_raw is None) or (not np.isfinite(E_raw)) else (E_raw / 60.0)

    # 单位镜面面积年能量
    area_total = N * bottom * high
    unit_kwh_per_m2 = (E_field_kwh / area_total) if area_total > 0 else 0.0

    return unit_kwh_per_m2, E_field_kwh


# ========= 适应度函数（PyGAD 2.20.0：3参数） =========
def fitness_func(ga_instance, solution, sol_idx):
    p = repair_and_decode(solution)
    centers, tower_xy = generate_layout(p)

    if centers.shape[0] < 6:
        return -1e6  # 太少的镜子直接丢弃

    unit_kwh_per_m2, E_field_kwh = simulate_layout(
        centers_xyz=centers,
        tower_xy=tower_xy,
        bottom=p['bottom'],
        high=p['high']
    )
    print(f"[fitness] 个体{sol_idx}: 单位能量={unit_kwh_per_m2:.3f}, 总能量={E_field_kwh:.3f}")

    # 约束惩罚：未达 60 kWh
    penalty = 0.0
    if E_field_kwh < THRESHOLD_KWH:
        gap = THRESHOLD_KWH - E_field_kwh
        penalty += 1e5 * (gap ** 2)

    # 工程约束：快速最近邻检查（最小镜心距 = bottom+5）
    min_sep = p['bottom'] + 5.0
    if centers.shape[0] > 1:
        C = centers[:, :2]
        for i in range(C.shape[0]):
            d = np.linalg.norm(C[i] - C, axis=1)
            d[i] = 1e9
            if d.min() < min_sep:
                penalty += 1e5 * (min_sep - d.min()) ** 2
                break

    return float(unit_kwh_per_m2 - penalty)


# ========= GA 配置并运行 =========
gene_space = [
    {'low': -R_FIELD_MAX, 'high': R_FIELD_MAX},  # tower_shift_y
    {'low': 2.0, 'high': 8.0},  # bottom
    {'low': 2.0, 'high': 8.0},  # high
    {'low': 2.0, 'high': 6.0},  # install_h
    {'low': 1.0, 'high': 12.0},  # n_rings
    {'low': 6.0, 'high': 120.0},  # n_per_ring
    {'low': R_FIELD_MIN, 'high': R_FIELD_MAX},  # r0
    {'low': 7.0, 'high': 50.0},  # dr
    {'low': 0.0, 'high': 2 * np.pi},  # ang_offset
]

ga = pygad.GA(
    num_generations=80,
    num_parents_mating=12,
    fitness_func=fitness_func,
    sol_per_pop=60,
    num_genes=len(gene_space),
    gene_space=gene_space,
    parent_selection_type="sss",
    keep_parents=4,
    crossover_type="single_point",
    mutation_type="random",
    mutation_percent_genes=25,
    allow_duplicate_genes=True,
    stop_criteria=["saturate_20"]
)

print("=== 开始遗传算法迭代 ===")
ga.run()
print("=== 遗传算法迭代结束 ===")
best_sol, best_fit, best_idx = ga.best_solution()
best_params = repair_and_decode(best_sol)

print("\n==== GA 最优参数 ====")
for k, v in best_params.items():
    print(f"{k}: {v}")
print("适应度（单位能量/面积 - 罚项）：", best_fit)

centers_best, tower_xy_best = generate_layout(best_params)
unit_kwh_per_m2, E_field_kwh = simulate_layout(
    centers_xyz=centers_best,
    tower_xy=tower_xy_best,
    bottom=best_params['bottom'],
    high=best_params['high']
)
N_best = centers_best.shape[0]
A_best = best_params['bottom'] * best_params['high']

print("\n==== 指标（真实物理计算） ====")
print("镜子数量 N =", N_best)
print("单镜面积 A =", A_best, "m^2")
print("单位镜面面积年平均输出热功率 =", unit_kwh_per_m2, "kWh/m^2")
print("场年能量 =", E_field_kwh, "kWh  (阈值 60 kWh)")
