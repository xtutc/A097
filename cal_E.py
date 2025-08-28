from cal_dni import cal_dni

h_altitude = 3  # 定日镜的海拔


def cal_E(N, eta_total, alpha_s, bottom, high):
    ret = 0  # 定日镜场的输出热功率
    for i in range(12):
        for j in range(5):
            ret = ret + N * cal_dni(h_altitude, alpha_s[i, j]) * eta_total[i, j] * bottom * high
    print(ret)
