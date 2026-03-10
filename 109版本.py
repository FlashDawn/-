"""
生态系数计算 - 109版本（重构版）

主要修复：
1. 修复数据类型不匹配问题（字典vs列表）
2. 修复inverse()函数的副作用
3. 修复Q_in的numpy矩阵类型问题
4. 优化生态系数计算公式，防止数值爆炸
5. 添加数值范围保护和调试信息
6. 添加文件夹存在性检查
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rc('font', family='SimHei')
import networkx as nx
import random
import os
from collections import defaultdict
from stream_graph import create_weighted_graph, find_maximum_flow


# ============================================================================
# 辅助函数模块（重构自C_R.py）
# ============================================================================

def normalize_dict(dict_N):
    """
    按比例归一化字典，使得所有值之和为 1。
    
    参数:
        dict_N: 字典类型的数据
    
    返回:
        归一化后的字典
    """
    total = sum(dict_N.values())
    if total == 0:
        return dict_N
    return {node: value / total for node, value in dict_N.items()}


def normalize_list(lst):
    """
    按比例归一化列表，使得所有值之和为 1。
    
    参数:
        lst: 列表类型的数据
    
    返回:
        归一化后的列表
    """
    total = sum(lst)
    if total == 0:
        return lst
    return [x / total for x in lst]


def C_RCBC_fixed(G, E_list, verbose=False):
    """
    计算相对中介中心度（Relative Betweenness Centrality）- 修复版
    
    修复：返回列表而非字典，与RCDC保持一致
    
    参数:
        G: NetworkX 有向加权图
        E_list: 生态系数列表
        verbose: 是否输出调试信息
    
    返回:
        列表，索引对应节点编号
    """
    n = len(E_list)
    betweenness_centrality = {node: 0.0 for node in G.nodes()}
    
    max_E = max(E_list) if max(E_list) > 0 else 1.0  # 防止除零
    
    # 对于图中的每一对节点，计算最短路径
    for s in G.nodes():
        for t in G.nodes():
            if s != t:
                try:
                    # 获取最短路径（只取一条，避免计算量过大）
                    path = nx.shortest_path(G, source=s, target=t, weight='weight')
                    
                    # 对路径中的中间节点，增加中介中心度
                    for node in path[1:-1]:  # 排除源节点和目标节点
                        # 使用生态系数加权
                        weight = (E_list[s] * E_list[t]) / (max_E * max_E)
                        betweenness_centrality[node] += weight
                        
                except nx.NetworkXNoPath:
                    continue
    
    # 相对化处理
    for key in betweenness_centrality:
        betweenness_centrality[key] = betweenness_centrality[key] * (max_E * max_E)
    
    # 归一化
    betweenness_centrality = normalize_dict(betweenness_centrality)
    
    # 转换为列表返回（关键修复！）
    result = [betweenness_centrality.get(i, 0.0) for i in range(n)]
    
    if verbose:
        print(f"  RCBC范围: [{min(result):.6f}, {max(result):.6f}]")
    
    return result


def C_RCCC_fixed(G, E_list, verbose=False):
    """
    计算相对接近中心度（Relative Closeness Centrality）- 修复版
    
    修复：返回列表而非字典
    
    参数:
        G: NetworkX 有向加权图
        E_list: 生态系数列表
        verbose: 是否输出调试信息
    
    返回:
        列表，索引对应节点编号
    """
    n = len(E_list)
    closeness_centrality = {}
    
    max_E = max(E_list) if max(E_list) > 0 else 1.0
    sum_E = sum(E_list)
    
    # 对于图中的每个节点，计算接近中心度
    for node in G.nodes():
        total_distance = 0.0
        reachable_nodes = 0
        
        for target in G.nodes():
            if node != target:
                try:
                    # 计算最短路径长度
                    shortest_path_length = nx.shortest_path_length(
                        G, source=node, target=target, weight='weight'
                    )
                    total_distance += shortest_path_length * E_list[target] / max_E
                    reachable_nodes += 1
                except nx.NetworkXNoPath:
                    continue
        
        # 计算接近中心度
        if total_distance > 0:
            closeness_centrality[node] = reachable_nodes / total_distance
        else:
            closeness_centrality[node] = 0.0
    
    # 相对化处理（防止除零）
    for key in closeness_centrality:
        denominator = sum_E - E_list[key]
        if denominator > 1e-10:
            closeness_centrality[key] = closeness_centrality[key] * max_E / denominator
        else:
            closeness_centrality[key] = 0.0
    
    # 归一化
    closeness_centrality = normalize_dict(closeness_centrality)
    
    # 转换为列表返回（关键修复！）
    result = [closeness_centrality.get(i, 0.0) for i in range(n)]
    
    if verbose:
        print(f"  RCCC范围: [{min(result):.6f}, {max(result):.6f}]")
    
    return result


def C_RCDC_fixed(G, E_list, verbose=False):
    """
    计算相对度中心度（Relative Degree Centrality）- 修复版
    
    修复：添加除零保护
    
    参数:
        G: NetworkX 有向加权图
        E_list: 生态系数列表
        verbose: 是否输出调试信息
    
    返回:
        列表，索引对应节点编号
    """
    RCDC = []
    E_sum = sum(E_list)
    
    for i in range(len(E_list)):
        sum_ = 0.0
        # 计算邻居节点的生态系数之和
        for node in list(G[i]):
            sum_ += E_list[node]
        
        # 防止除零
        denominator = E_sum - E_list[i]
        if denominator > 1e-10:
            RCDC.append(sum_ / denominator)
        else:
            RCDC.append(0.0)
    
    if verbose:
        print(f"  RCDC范围: [{min(RCDC):.6f}, {max(RCDC):.6f}]")
    
    return RCDC


def compute_inverse_matrix(n, G):
    """
    计算矩阵的倒数（修复版）
    
    修复：创建副本，避免修改原矩阵
    
    参数:
        n: 矩阵维度
        G: 输入矩阵
    
    返回:
        倒数矩阵
    """
    G_copy = G.copy()  # 关键修复：先复制！
    for i in range(n):
        for j in range(n):
            if G_copy[i, j] != 0:
                G_copy[i, j] = 1.0 / G_copy[i, j]
    return G_copy


def replace_zeros_with_min(lst):
    """
    将列表中的0替换为非零最小值
    
    参数:
        lst: 输入列表
    
    返回:
        处理后的列表
    """
    non_zero_values = [x for x in lst if x > 1e-10]
    if not non_zero_values:
        return lst
    
    non_zero_min = min(non_zero_values)
    return [non_zero_min if x < 1e-10 else x for x in lst]


def top_n_largest_with_indices(data, n=10):
    """
    找出列表或字典中最大的n个值及其索引
    
    参数:
        data: 列表或字典
        n: 返回的数量
    
    返回:
        (values, indices): 值列表和索引列表
    """
    if isinstance(data, dict):
        sorted_items = sorted(data.items(), key=lambda x: x[1], reverse=True)[:n]
        indices = [k for k, v in sorted_items]
        values = [v for k, v in sorted_items]
    else:
        lst_dict = {i: data[i] for i in range(len(data))}
        sorted_items = sorted(lst_dict.items(), key=lambda x: x[1], reverse=True)[:n]
        indices = [k for k, v in sorted_items]
        values = [v for k, v in sorted_items]
    
    return values, indices


# ============================================================================
# 主实验流程
# ============================================================================

def main():
    """主实验函数"""
    
    print("=" * 80)
    print("生态系数计算实验 - 109版本（重构版）")
    print("=" * 80)
    
    # 创建输出文件夹
    os.makedirs("out", exist_ok=True)
    
    # -------------------------------------------------------------------------
    # 第一阶段：生成实验数据
    # -------------------------------------------------------------------------
    print("\n[阶段1] 生成流网络数据...")
    
    num_periods = 50  # 时间周期数
    G_list = []
    layers_list = []
    weights_list = []
    
    for i in range(num_periods):
        graph, graph_layers, node_weights = create_weighted_graph()
        G_list.append(graph)
        layers_list.append(graph_layers)
        weights_list.append(list(node_weights.values()))
        
        if (i + 1) % 10 == 0:
            print(f"  已生成 {i + 1}/{num_periods} 个网络")
    
    n = len(G_list[0].nodes())  # 节点数量
    print(f"  完成！共生成 {num_periods} 个网络，每个网络有 {n} 个节点")
    
    # -------------------------------------------------------------------------
    # 第二阶段：初始化
    # -------------------------------------------------------------------------
    print("\n[阶段2] 初始化参数...")
    
    # 初始化共生系数矩阵 λ₀
    lmb_0_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if weights_list[0][j] > 0:
                lmb_0_matrix[i, j] = float(weights_list[0][i]) / float(weights_list[0][j])
            else:
                lmb_0_matrix[i, j] = 1.0
    
    # 初始化生态系数 E₀（使用PageRank）
    pgr = nx.pagerank(G_list[0], weight='weight')
    pgr = dict(sorted(pgr.items()))
    E_0_list = list(pgr.values())
    
    # 初始化资源矩阵 Q₀
    Q_0_matrix = nx.adjacency_matrix(G_list[0], weight='weight').todense()
    Q_0_in = np.sum(Q_0_matrix, axis=0)
    Q_0_in = np.asarray(Q_0_in).flatten()  # 关键修复：转换为一维数组
    
    print(f"  初始化完成")
    print(f"  初始生态系数范围: [{min(E_0_list):.6f}, {max(E_0_list):.6f}]")
    print(f"  初始资源范围: [{Q_0_in.min():.2f}, {Q_0_in.max():.2f}]")
    
    # -------------------------------------------------------------------------
    # 第三阶段：迭代计算
    # -------------------------------------------------------------------------
    print("\n[阶段3] 开始迭代计算...\n")
    
    # 初始化迭代变量
    E_last = E_0_list
    lmb_last = lmb_0_matrix
    Q_ij_matrix_last = Q_0_matrix
    Q_in_last = Q_0_in
    delta = 0.8  # 淘汰系数
    
    # 迭代计算（使用第2-50期数据）
    graphs_to_process = G_list[1:]
    
    for period_idx, g in enumerate(graphs_to_process, start=1):
        print(f"--- 第 {period_idx} 期 ---")
        
        # 获取当期邻接矩阵
        W_ij_matrix = nx.adjacency_matrix(g, weight='weight').todense()
        
        # 更新共生系数矩阵 λ
        lmb_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if Q_in_last[j] > 1e-10:
                    lmb_matrix[i, j] = W_ij_matrix[i, j] / Q_in_last[j]
                else:
                    lmb_matrix[i, j] = 0.0
        
        # 更新累计资源矩阵 Q（考虑资源衰减）
        Q_ij_matrix = Q_ij_matrix_last * delta + W_ij_matrix
        
        # 计算资源流入和流出
        Q_in = np.sum(Q_ij_matrix, axis=0)
        Q_in = np.asarray(Q_in).flatten()  # 转换为一维数组
        Q_out = np.sum(Q_ij_matrix, axis=1)
        Q_out = np.asarray(Q_out).flatten()
        Q_t_in = np.sum(W_ij_matrix, axis=0)
        Q_t_in = np.asarray(Q_t_in).flatten()
        
        # 计算共生系数的流入和流出
        lmb_in = np.sum(lmb_matrix, axis=0)
        lmb_out = np.sum(lmb_matrix, axis=1)
        
        # 计算逆矩阵（用于最短路径计算）
        Q_inverse = compute_inverse_matrix(n, Q_ij_matrix_last)
        
        # 构建图
        G_Q = nx.from_numpy_array(Q_ij_matrix, create_using=nx.DiGraph)
        G_inverse = nx.from_numpy_array(Q_inverse, create_using=nx.DiGraph)
        
        # 计算三种相对中心度（修复版）
        print("  计算中心度指标...")
        RCBC_t = C_RCBC_fixed(G_inverse, E_last, verbose=True)
        RCCC_t = C_RCCC_fixed(G_inverse, E_last, verbose=True)
        RCDC_t = C_RCDC_fixed(G_inverse, E_last, verbose=True)
        
        # 计算新的生态系数 E
        print("  计算生态系数...")
        E_now = [0.0] * n
        sum_Q_in = sum(Q_in)
        
        for i in range(n):
            # 计算共生影响
            sum_lmb_in = 0.0
            for j in range(n):
                sum_lmb_in += lmb_last[j, i] * E_last[j]
            
            # 防止除零
            denominator = max(lmb_out[i] * E_last[i], 1e-10)
            
            # 修复后的公式（移除过度放大因子）
            if sum_Q_in > 0:
                resource_factor = Q_in[i] / sum_Q_in
                centrality_factor = RCBC_t[i] * RCCC_t[i] * RCDC_t[i]
                symbiosis_factor = sum_lmb_in / denominator
                
                E_now[i] = resource_factor * centrality_factor * symbiosis_factor
            else:
                E_now[i] = 0.0
        
        # 处理零值和归一化
        E_now = replace_zeros_with_min(E_now)
        E_now = normalize_list(E_now)
        
        print(f"  生态系数范围: [{min(E_now):.6f}, {max(E_now):.6f}]")
        
        # 计算PageRank作为对照
        pgr_Q = nx.pagerank(G_Q, weight='weight')
        
        # 提取Top 10节点
        top_values_E, top_indices_E = top_n_largest_with_indices(E_now, 10)
        top_values_Q, top_indices_Q = top_n_largest_with_indices(Q_in, 10)
        top_values_Q_t, top_indices_Q_t = top_n_largest_with_indices(Q_t_in, 10)
        top_values_pgr, top_indices_pgr = top_n_largest_with_indices(pgr_Q, 10)
        
        # 保存CSV文件
        # 文件1：Top 10对比
        df_top10 = pd.DataFrame({
            "index_E": top_indices_E,
            "E_value": top_values_E,
            "index_PGR": top_indices_pgr,
            "PGR_value": top_values_pgr
        })
        df_top10.to_csv(f"output_{period_idx}.csv", index=False)
        
        # 文件2：全部节点数据
        df_all = pd.DataFrame({
            "E_value": E_now,
            "PGR_value": list(pgr_Q.values()),
            "Q_in": Q_in,
            "Q_t_in": Q_t_in
        })
        df_all.to_csv(f"out/output_{period_idx}.csv", index=False)
        
        # 输出结果
        print(f"  生态系数E Top 10: {[f'{v:.6f}' for v in top_values_E[:5]]}...")
        print(f"  对应索引: {top_indices_E[:5]}...")
        print(f"  PageRank Top 10: {[f'{v:.6f}' for v in top_values_pgr[:5]]}...")
        print(f"  对应索引: {top_indices_pgr[:5]}...")
        print()
        
        # 更新上一期数据
        E_last = E_now
        lmb_last = lmb_matrix
        Q_ij_matrix_last = Q_ij_matrix
        Q_in_last = Q_in
    
    print("=" * 80)
    print("实验完成！")
    print(f"输出文件：output_1.csv ~ output_{len(graphs_to_process)}.csv")
    print(f"详细数据：out/output_1.csv ~ out/output_{len(graphs_to_process)}.csv")
    print("=" * 80)


# ============================================================================
# 程序入口
# ============================================================================

if __name__ == "__main__":
    main()

