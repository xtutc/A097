def cal_output_vector(e_n, e_in):
    """计算反射单位向量"""
    # e_n 单位法向量
    # e_in 入射光线单位向量
    return 2 * (e_n * e_in) @ e_in - e_n
