"""
生态系数计算 - 109版本 V2（基于新模型结构）

核心改进：
1. 采用 WA × PA × IN 三维模型结构
2. 新增地位水平 WA = PoRH × PD（资源占比 × 循环指标）
3. 新增影响能力 PA = RAI × RCDC × RCBC（相对优势 × 度中心度 × 中介中心度）
4. 新增内部性质 IN = SP × RCCC × ψ（自促性 × 接近中心度）
5. RCDC考虑双向邻居（前驱+后继）
6. 共生影响改为RAI（比率形式）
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
from 可视化模块 import (visualize_network_with_top5, visualize_all_periods, plot_E_evolution,
                          visualize_all_periods_pagerank, plot_pagerank_evolution)

# ============================================================================
# 全局配置参数
# ============================================================================
seed = 42  # 随机种子，确保结果可重复
SMOOTHING_ALPHA = 0.3  # 平滑系数：0.7表示70%当期值+30%上期值（范围0-1）
                       # α=1.0: 无平滑，完全使用当期值
                       # α=0.5: 当期和上期各占50%
                       # α=0.3: 更平滑，70%上期值
ENABLE_VISUALIZATION = True  # 是否生成可视化图片

# ============================================================================
# 辅助函数模块
# ============================================================================

def normalize_dict(dict_N):
    """按比例归一化字典，使得所有值之和为 1。"""
    total = sum(dict_N.values())
    if total == 0:
        return dict_N
    return {node: value / total for node, value in dict_N.items()}


def normalize_list(lst):
    """按比例归一化列表，使得所有值之和为 1。"""
    total = sum(lst)
    if total == 0:
        return lst
    return [x / total for x in lst]


def compute_inverse_matrix(n, G):
    """
    计算矩阵的倒数（用于最短路径）
    
    参数:
        n: 矩阵维度
        G: 输入矩阵
    
    返回:
        倒数矩阵
    """
    G_copy = G.copy()
    for i in range(n):
        for j in range(n):
            if G_copy[i, j] != 0:
                G_copy[i, j] = 1.0 / G_copy[i, j]
    return G_copy


def replace_zeros_with_min(lst):
    """将列表中的0替换为非零最小值"""
    non_zero_values = [x for x in lst if x > 1e-10]
    if not non_zero_values:
        return lst
    non_zero_min = min(non_zero_values)
    return [non_zero_min if x < 1e-10 else x for x in lst]


def top_n_largest_with_indices(data, n=10):
    """找出列表或字典中最大的n个值及其索引"""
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
# 核心中心度计算（新版本）
# ============================================================================

def C_RCDC_v2(G, E_list, verbose=False):
    """
    相对度中心度 - 新版本
    
    改进：考虑双向邻居（前驱+后继）
    
    参数:
        G: NetworkX 有向图
        E_list: 生态系数列表
    
    返回:
        RCDC列表
    """
    n = len(E_list)
    RCDC = []
    E_sum = sum(E_list)
    
    for i in range(n):
        # 获取所有邻居（前驱+后继）
        predecessors = set(G.predecessors(i)) if G.has_node(i) else set()
        successors = set(G.successors(i)) if G.has_node(i) else set()
        neighbors = predecessors | successors
        
        if not neighbors:
            RCDC.append(0.0)
            continue
        
        # 计算邻居的生态系数之和
        sum_neighbors = sum(E_list[n] for n in neighbors)
        
        # 相对化
        denominator = E_sum - E_list[i]
        if denominator > 1e-10:
            RCDC.append(sum_neighbors / denominator)
        else:
            RCDC.append(0.0)
    
    if verbose:
        print(f"  RCDC范围: [{min(RCDC):.6f}, {max(RCDC):.6f}]")
    
    return RCDC


def C_RCBC_v2(G, E_list, verbose=False):
    """
    相对中介中心度 - 新版本
    
    改进：使用新的标准化方式
    
    参数:
        G: NetworkX 有向图
        E_list: 生态系数列表
    
    返回:
        RCBC列表
    """
    n = len(E_list)
    bc = np.zeros(n)
    E_max = max(E_list) if max(E_list) > 0 else 1.0
    
    # 计算每个节点的中介中心度
    for j in range(n):
        for k in range(n):
            if j == k:
                continue
            
            try:
                # 获取所有最短路径
                all_paths = list(nx.all_shortest_paths(G, source=j, target=k, weight='weight'))
                total_paths = len(all_paths)
                
                # 统计每个节点在多少条路径中
                for i in range(n):
                    if i == j or i == k:
                        continue
                    through = sum(1 for p in all_paths if i in p[1:-1])
                    
                    # 加权
                    w_jk = (E_list[j] * E_list[k]) / (E_max ** 2 + 1e-12)
                    bc[i] += (through / total_paths) * w_jk
                    
            except nx.NetworkXNoPath:
                continue
    
    # 标准化：除以所有节点对的权重和
    denom = sum((E_list[j] * E_list[k]) 
                for j in range(n) for k in range(n) if j != k) + 1e-12
    bc = bc / denom
    
    if verbose:
        print(f"  RCBC范围: [{min(bc):.6f}, {max(bc):.6f}]")
    
    return bc.tolist()


def C_RCCC_v2(G, E_list, verbose=False):
    """
    相对接近中心度 - 新版本
    
    参数:
        G: NetworkX 有向图
        E_list: 生态系数列表
    
    返回:
        RCCC列表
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


# ============================================================================
# 新模型组件
# ============================================================================

def calc_WA(Q_in, Q_out, n, verbose=False):
    """
    计算地位水平 WA = PoRH × PD
    
    参数:
        Q_in: 输入资源数组
        Q_out: 输出资源数组
        n: 节点数量
    
    返回:
        WA数组
    """
    Q_total = sum(Q_in)
    
    # PoRH: 资源占比
    PoRH = np.array([Q_in[i] / Q_total if Q_total > 0 else 0 for i in range(n)])
    
    # PD: 循环指标
    # Cir_i = (strength + ide + ode) / 2
    # strength = ide + ode（对于有向图）
    Cir = np.zeros(n)
    for i in range(n):
        strength = Q_in[i] + Q_out[i]  # 总强度
        Cir[i] = (strength + Q_in[i] + Q_out[i]) / 2.0
    
    Cir_total = sum(Cir)
    PD = np.array([Cir[i] / Cir_total if Cir_total > 0 else 0 for i in range(n)])
    
    WA = PoRH * PD
    
    if verbose:
        print(f"  WA范围: [{min(WA):.6f}, {max(WA):.6f}]")
    
    return WA


def calc_PA(lmb_matrix, E_last, RCDC, RCBC, n, verbose=False):
    """
    计算影响能力 PA = RAI × RCDC × RCBC
    
    参数:
        lmb_matrix: 共生系数矩阵
        E_last: 上期生态系数
        RCDC: 度中心度
        RCBC: 中介中心度
        n: 节点数量
    
    返回:
        PA数组
    """
    # RAI: 相对优势指数
    RAI = np.zeros(n)
    for i in range(n):
        # 输入共生影响
        sum_lmb_in = sum(lmb_matrix[j, i] * E_last[j] for j in range(n))
        # 输出共生影响
        sum_lmb_out = sum(lmb_matrix[i, j] * E_last[i] for j in range(n))
        
        # 防止数值爆炸：使用更大的保护值，并限制RAI的最大值
        if sum_lmb_out > 1e-6:
            RAI[i] = sum_lmb_in / sum_lmb_out
            # 限制RAI的范围，防止极端值
            RAI[i] = min(RAI[i], 100.0)  # 限制最大值为100
        else:
            RAI[i] = 1.0  # 如果输出影响太小，设为中性值1
    
    # PA = RAI × RCDC × RCBC
    # 为了防止PA全为0，当RCBC太小时，使用RCDC作为替代
    RCBC_array = np.array(RCBC)
    RCDC_array = np.array(RCDC)
    
    # 如果RCBC的最大值太小，说明网络中介性不明显，使用简化公式
    if max(RCBC_array) < 1e-6:
        # 使用 PA = RAI × RCDC（忽略RCBC）
        PA = RAI * RCDC_array
        if verbose:
            print(f"  ⚠️ RCBC过小，使用简化公式: PA = RAI × RCDC")
    else:
        PA = RAI * RCDC_array * RCBC_array
    
    if verbose:
        print(f"  RAI范围: [{min(RAI):.6f}, {max(RAI):.6f}]")
        print(f"  PA范围: [{min(PA):.6f}, {max(PA):.6f}]")
    
    return PA


def calc_IN(lmb_matrix, RCCC, n, psi=None, verbose=False):
    """
    计算内部性质 IN = SP × RCCC × ψ
    
    参数:
        lmb_matrix: 共生系数矩阵
        RCCC: 接近中心度
        n: 节点数量
        psi: 其他属性因子（默认为1）
    
    返回:
        IN数组
    """
    # SP: 自促性（自循环共生系数）
    SP = np.array([lmb_matrix[i, i] for i in range(n)])
    
    # ψ: 其他属性（文档未给出，暂设为1）
    if psi is None:
        psi = np.ones(n)
    
    # IN = SP × RCCC × ψ
    IN = SP * np.array(RCCC) * psi
    
    if verbose:
        print(f"  SP范围: [{min(SP):.6f}, {max(SP):.6f}], 均值: {np.mean(SP):.6f}")
        print(f"  RCCC均值: {np.mean(RCCC):.6f}")
        print(f"  IN范围: [{min(IN):.6f}, {max(IN):.6f}], 均值: {np.mean(IN):.6f}")
    
    return IN


# ============================================================================
# 主实验流程
# ============================================================================

def main():
    """主实验函数"""
    
    print("=" * 80)
    print("生态系数计算实验 - 109版本 V2（新模型结构）")
    print("=" * 80)
    
    # 创建输出文件夹
    os.makedirs("out_v2", exist_ok=True)
    
    # -------------------------------------------------------------------------
    # 第一阶段：生成实验数据
    # -------------------------------------------------------------------------
    print("\n[阶段1] 生成流网络数据...")
    
    num_periods = 50  # 时间周期数
    G_list = []
    layers_list = []
    weights_list = []
    all_nodes_set = set()  # 收集所有出现过的节点
    
    for i in range(num_periods):
        graph, graph_layers, node_weights = create_weighted_graph()
        G_list.append(graph)
        layers_list.append(graph_layers)
        weights_list.append(node_weights)  # 保留字典格式
        all_nodes_set.update(graph.nodes())  # 收集所有节点
        
        if (i + 1) % 10 == 0:
            print(f"  已生成 {i + 1}/{num_periods} 个网络")
    
    # 使用最后一个网络的节点作为标准（节点数最多）
    n = len(G_list[-1].nodes())
    all_nodes = sorted(G_list[-1].nodes())  # 排序后的节点列表
    node_to_idx = {node: idx for idx, node in enumerate(all_nodes)}  # 节点到索引的映射
    
    print(f"  完成！共生成 {num_periods} 个网络")
    print(f"  节点数演化: {len(G_list[0].nodes())} → {len(G_list[-1].nodes())} 个节点")
    print(f"  固定维度: {n} 个节点（使用最终网络的节点集）")
    
    # -------------------------------------------------------------------------
    # 第二阶段：初始化（使用固定的节点映射）
    # -------------------------------------------------------------------------
    print("\n[阶段2] 初始化参数...")
    
    # 创建辅助函数：将图转换为固定维度的矩阵
    def graph_to_fixed_matrix(G, all_nodes, node_to_idx):
        """将任意大小的图转换为固定维度(n×n)的矩阵"""
        n = len(all_nodes)
        matrix = np.zeros((n, n))
        
        for u, v, data in G.edges(data=True):
            if u in node_to_idx and v in node_to_idx:
                i = node_to_idx[u]
                j = node_to_idx[v]
                matrix[i, j] = data.get('weight', 1.0)
        
        return matrix
    
    # 使用第一个网络初始化（转换为固定维度）
    Q_0_matrix = graph_to_fixed_matrix(G_list[0], all_nodes, node_to_idx)
    
    # 计算初始资源
    Q_0_in = np.sum(Q_0_matrix, axis=0)
    Q_0_out = np.sum(Q_0_matrix, axis=1)
    Q_0_total = sum(Q_0_in) + 1e-10
    
    # 初始化共生系数矩阵 λ₀
    lmb_0_matrix = np.zeros((n, n))
    
    # 获取第一个网络的节点权重（映射到固定维度）
    weights_0 = np.zeros(n)
    for node in G_list[0].nodes():
        if node in node_to_idx:
            idx = node_to_idx[node]
            weights_0[idx] = weights_list[0].get(node, 1.0)
    
    for i in range(n):
        for j in range(n):
            if i == j:
                # 初始自促性 = 节点初始资源占比
                lmb_0_matrix[i, i] = Q_0_in[i] / Q_0_total if Q_0_total > 0 else 1.0/n
            else:
                # 初始共生系数基于节点权重比
                if weights_0[j] > 1e-10:
                    lmb_0_matrix[i, j] = weights_0[i] / weights_0[j]
                else:
                    lmb_0_matrix[i, j] = 1.0
    
    # 初始化生态系数 E₀（使用PageRank，映射到固定维度）
    E_0_list = np.ones(n) / n  # 先用均匀分布
    
    # 计算第一个网络的PageRank
    pgr_0 = nx.pagerank(G_list[0], weight='weight')
    for node, pr_value in pgr_0.items():
        if node in node_to_idx:
            idx = node_to_idx[node]
            E_0_list[idx] = pr_value
    
    # 归一化（因为可能有些节点不在第一个网络中）
    E_0_list = E_0_list / E_0_list.sum()
    E_0_list = E_0_list.tolist()
    
    print(f"  初始化完成")
    print(f"  初始存在的节点数: {len(G_list[0].nodes())}")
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
    Q_out_last = Q_0_out
    delta = 0.8  # 淘汰系数
    
    # 存储所有期的生态系数和PageRank（用于可视化）
    E_values_all_periods = [E_0_list]  # 第0期
    
    # 计算第0期的PageRank
    pgr_0_raw = nx.pagerank(nx.from_numpy_array(Q_0_matrix, create_using=nx.DiGraph), weight='weight')
    
    # 将数字索引转换为节点名
    pgr_0 = {}
    for idx, value in pgr_0_raw.items():
        node_name = all_nodes[idx]  # 将数字索引转换为节点名
        pgr_0[node_name] = value
    
    pgr_values_all_periods = [pgr_0]  # 第0期PageRank
    
    # 构建节点类型字典（从节点名称推断）
    node_type_dict = {}
    for node in all_nodes:
        node_name = str(node)
        if node_name.startswith('Cor'):
            node_type_dict[node] = 0
        elif node_name.startswith('Hub'):
            node_type_dict[node] = 1
        elif node_name.startswith('Bri'):
            node_type_dict[node] = 2
        elif node_name.startswith('Sup'):
            node_type_dict[node] = 3
        elif node_name.startswith('Con'):
            node_type_dict[node] = 4
        else:
            node_type_dict[node] = 0
    
    # 迭代计算（使用第2-50期数据）
    graphs_to_process = G_list[1:]
    
    for period_idx, g in enumerate(graphs_to_process, start=1):
        print(f"--- 第 {period_idx} 期 ---")
        print(f"  当期网络: {len(g.nodes())} 个节点, {len(g.edges())} 条边")
        
        # 获取当期邻接矩阵（转换为固定维度）
        W_ij_matrix = graph_to_fixed_matrix(g, all_nodes, node_to_idx)
        
        # 更新共生系数矩阵 λ
        lmb_matrix = np.zeros((n, n))
        Q_total = sum(Q_in_last) + 1e-10  # 总资源量
        
        for i in range(n):
            for j in range(n):
                if i == j:
                    # 对角线：自促性 = 节点资源占比
                    # 表示节点i对自身的影响（基于资源量的自我维持能力）
                    # 资源多的节点有更强的自促性
                    lmb_matrix[i, i] = Q_in_last[i] / Q_total
                else:
                    # 非对角线：λ[i,j] = Q_ji / Q_i^{t-1}
                    if Q_in_last[i] > 1e-10:
                        lmb_matrix[i, j] = W_ij_matrix[j, i] / Q_in_last[i]
                    else:
                        lmb_matrix[i, j] = 0.0
        
        # 更新累计资源矩阵 Q（考虑资源衰减）
        Q_ij_matrix = Q_ij_matrix_last * delta + W_ij_matrix
        
        # 计算资源流入和流出
        Q_in = np.sum(Q_ij_matrix, axis=0)
        Q_in = np.asarray(Q_in).flatten()
        Q_out = np.sum(Q_ij_matrix, axis=1)
        Q_out = np.asarray(Q_out).flatten()
        
        # 计算逆矩阵（用于最短路径计算）
        Q_inverse = compute_inverse_matrix(n, Q_ij_matrix_last)
        
        # 构建图（使用固定维度的矩阵）
        # 注意：这里的图节点编号是0到n-1的整数，对应all_nodes中的节点
        G_Q = nx.from_numpy_array(Q_ij_matrix, create_using=nx.DiGraph)
        G_inverse = nx.from_numpy_array(Q_inverse, create_using=nx.DiGraph)
        
        # =====================================================================
        # 核心：计算三种中心度（新版本）
        # =====================================================================
        print("  计算中心度指标...")
        RCDC_t = C_RCDC_v2(G_inverse, E_last, verbose=True)
        RCBC_t = C_RCBC_v2(G_inverse, E_last, verbose=True)
        RCCC_t = C_RCCC_v2(G_inverse, E_last, verbose=True)
        
        # =====================================================================
        # 核心：计算新的生态系数 E（新模型结构）
        # =====================================================================
        print("  计算生态系数（新模型：WA × PA × IN）...")
        
        # 1. 计算地位水平 WA
        WA = calc_WA(Q_in, Q_out, n, verbose=True)
        
        # 2. 计算影响能力 PA
        PA = calc_PA(lmb_matrix, E_last, RCDC_t, RCBC_t, n, verbose=True)
        
        # 3. 计算内部性质 IN
        IN = calc_IN(lmb_matrix, RCCC_t, n, verbose=True)
        
        # 4. 综合计算生态系数
        E_now = WA * PA * IN
        
        # 处理异常值和归一化
        E_now = replace_zeros_with_min(E_now.tolist())
        E_now = normalize_list(E_now)
        
        # =====================================================================
        # 平滑处理：与上期生态系数进行加权平均，增加连续性
        # =====================================================================
        E_now_smoothed = []
        for i in range(n):
            # 平滑公式：E_smooth = α × E_now + (1-α) × E_last
            # α越大，当期影响越大；α越小，变化越平滑
            E_smooth = SMOOTHING_ALPHA * E_now[i] + (1 - SMOOTHING_ALPHA) * E_last[i]
            E_now_smoothed.append(E_smooth)
        
        # 再次归一化（确保和为1）
        E_now = normalize_list(E_now_smoothed)
        
        # 计算变化幅度
        max_change = max(abs(E_now[i] - E_last[i]) for i in range(n))
        avg_change = sum(abs(E_now[i] - E_last[i]) for i in range(n)) / n
        
        print(f"  生态系数E范围: [{min(E_now):.6f}, {max(E_now):.6f}]")
        print(f"  最大变化: {max_change:.6f}, 平均变化: {avg_change:.6f}")
        
        # 计算PageRank作为对照
        pgr_Q_raw = nx.pagerank(G_Q, weight='weight')
        
        # 将数字索引转换为节点名
        pgr_Q = {}
        for idx, value in pgr_Q_raw.items():
            node_name = all_nodes[idx]  # 将数字索引转换为节点名
            pgr_Q[node_name] = value
        
        # 提取Top 10节点
        top_values_E, top_indices_E = top_n_largest_with_indices(E_now, 10)
        top_values_Q, top_indices_Q = top_n_largest_with_indices(Q_in, 10)
        top_values_pgr, top_indices_pgr = top_n_largest_with_indices(pgr_Q, 10)
        
        # 保存CSV文件
        # 文件1：Top 10对比
        df_top10 = pd.DataFrame({
            "index_E": top_indices_E,
            "E_value": top_values_E,
            "index_PGR": top_indices_pgr,
            "PGR_value": top_values_pgr
        })
        df_top10.to_csv(f"output_v2_{period_idx}.csv", index=False)
        
        # 文件2：全部节点数据（包含WA/PA/IN分解）
        df_all = pd.DataFrame({
            "E_value": E_now,
            "WA": WA,
            "PA": PA,
            "IN": IN,
            "PGR_value": list(pgr_Q.values()),
            "Q_in": Q_in,
            "Q_out": Q_out
        })
        df_all.to_csv(f"out_v2/output_{period_idx}.csv", index=False)
        
        # 输出结果
        print(f"  生态系数E Top 5: {[f'{v:.6f}' for v in top_values_E[:5]]}")
        print(f"  对应索引: {top_indices_E[:5]}")
        print(f"  PageRank Top 5: {[f'{v:.6f}' for v in top_values_pgr[:5]]}")
        print(f"  对应索引: {top_indices_pgr[:5]}")
        print()
        
        # 存储当期生态系数和PageRank（用于可视化）
        E_values_all_periods.append(E_now)
        pgr_values_all_periods.append(pgr_Q)
        
        # 更新上一期数据
        E_last = E_now
        lmb_last = lmb_matrix
        Q_ij_matrix_last = Q_ij_matrix
        Q_in_last = Q_in
        Q_out_last = Q_out
    
    print("=" * 80)
    print("实验完成！")
    print(f"输出文件：output_v2_1.csv ~ output_v2_{len(graphs_to_process)}.csv")
    print(f"详细数据：out_v2/output_1.csv ~ out_v2/output_{len(graphs_to_process)}.csv")
    print("=" * 80)
    
    # -------------------------------------------------------------------------
    # 第四阶段：生成网络结构图（指定期数）
    # -------------------------------------------------------------------------
    print("\n[阶段4] 生成指定期数的网络结构图...")
    
    # 生成指定期数的网络结构图
    target_periods = [0, 14, 34, 49]
    phase_info = {
        0: "孵化期开始",
        14: "孵化期结束", 
        34: "成长期结束",
        49: "成熟期结束"
    }
    
    def create_simple_network_structure_plot(G, period_idx, phase_info=None):
        """生成简单的网络结构图（使用生态系数可视化样式，但无数值标记）"""
        import matplotlib.pyplot as plt
        import networkx as nx
        
        # 节点类型颜色和标签（与生态系数可视化保持一致）
        TYPE_COLORS = ['red', 'teal', 'blue', 'orange', 'lightgreen']
        TYPE_LABELS = ['Core', 'Hub', 'Bridge', 'Supplier', 'Consumer']
        
        # 根据节点数量动态调整图片大小（与生态系数可视化保持一致）
        num_nodes = len(G.nodes())
        if num_nodes <= 30:
            fig_height = 5
        elif num_nodes <= 60:
            fig_height = 5
        else:
            fig_height = 5
        
        fig, ax = plt.subplots(figsize=(18, fig_height))
        
        # 创建分层布局（使用与生态系数可视化相同的布局算法）
        def create_layered_layout(G, node_type_dict, node_to_idx, all_nodes):
            """创建分层布局（与生态系数可视化保持一致）"""
            pos = {}
            
            # 按类型分组节点
            nodes_by_type = {i: [] for i in range(5)}
            for node in G.nodes():
                node_name = str(node)
                if node_name.startswith('Cor'):
                    node_type = 0
                elif node_name.startswith('Hub'):
                    node_type = 1
                elif node_name.startswith('Bri'):
                    node_type = 2
                elif node_name.startswith('Sup'):
                    node_type = 3
                elif node_name.startswith('Con'):
                    node_type = 4
                else:
                    node_type = 0
                nodes_by_type[node_type].append(node)
            
            # 为每个节点分配位置（使用网格布局避免过度拉伸）
            for node_type, nodes in nodes_by_type.items():
                if not nodes:
                    continue
                    
                # 计算网格布局
                cols = max(1, int(np.ceil(np.sqrt(len(nodes)))))
                rows = max(1, int(np.ceil(len(nodes) / cols)))
                
                for i, node in enumerate(nodes):
                    col = i % cols
                    row = i // cols
                    
                    # 基础位置
                    base_x = node_type * 3.0
                    base_y = 0
                    
                    # 网格偏移
                    offset_x = (col - (cols-1)/2) * 0.3
                    offset_y = (row - (rows-1)/2) * 0.3
                    
                    pos[node] = (base_x + offset_x, base_y + offset_y)
            
            return pos
        
        # 创建布局
        pos = create_layered_layout(G, {}, {}, list(G.nodes()))
        
        # 准备节点颜色和大小（统一大小，不突出任何节点）
        node_colors = []
        node_sizes = []
        
        for node in G.nodes():
            # 确定节点类型
            node_name = str(node)
            if node_name.startswith('Cor'):
                node_type = 0
            elif node_name.startswith('Hub'):
                node_type = 1
            elif node_name.startswith('Bri'):
                node_type = 2
            elif node_name.startswith('Sup'):
                node_type = 3
            elif node_name.startswith('Con'):
                node_type = 4
            else:
                node_type = 0
            
            # 统一颜色和大小（不突出任何节点）
            node_colors.append(TYPE_COLORS[node_type])
            node_sizes.append(300)  # 统一大小
        
        # 绘制边（与生态系数可视化保持一致）
        nx.draw_networkx_edges(G, pos, alpha=0.2, width=0.5, 
                              edge_color='gray', arrows=True, 
                              arrowsize=10, ax=ax)
        
        # 绘制节点（与生态系数可视化保持一致）
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                              node_size=node_sizes, alpha=0.8, ax=ax)
        
        # 不绘制任何标签（保持简洁）
        
        # 设置坐标轴范围（与生态系数可视化保持一致）
        ax.set_xlim(-1, 13)
        ax.set_ylim(-5, 5)
        
        # 添加类型分隔线和标签（与生态系数可视化保持一致）
        for i in range(5):
            x = i * 3.0
            ax.axvline(x=x, color='lightgray', linestyle='--', linewidth=1, alpha=0.5)
            ax.text(x, 4.5, TYPE_LABELS[i], fontsize=12, fontweight='bold',
                   ha='center', va='bottom')
        
        # 添加图例（与生态系数可视化保持一致）
        # legend_elements = []
        
        # # 类型图例
        # for type_idx, label in enumerate(TYPE_LABELS):
        #     legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
        #                                     markerfacecolor=TYPE_COLORS[type_idx], 
        #                                     markersize=10, label=label))
        
        # ax.legend(handles=legend_elements, loc='upper right', fontsize=10, 
        #          framealpha=0.9, bbox_to_anchor=(1.15, 1))
        
        # 设置标题（与生态系数可视化格式保持一致）
        title = f"第 {period_idx} 期动态网络结构"
        if phase_info:
            title += f" ({phase_info})"
        
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        
        # 添加统计信息（与生态系数可视化格式保持一致）
        stats_text = f"节点数: {G.number_of_nodes()}, 边数: {G.number_of_edges()}"
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=12,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 保存图片
        os.makedirs("网络结构图", exist_ok=True)
        save_path = f"网络结构图/network_structure_period_{period_idx:02d}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    # 生成指定期数的网络结构图
    for period_idx in target_periods:
        if period_idx < len(G_list):
            G = G_list[period_idx]
            info = phase_info.get(period_idx, "")
            save_path = create_simple_network_structure_plot(G, period_idx, info)
            print(f"  已生成第 {period_idx} 期网络结构图: {save_path}")
            print(f"    节点数: {G.number_of_nodes()}, 边数: {G.number_of_edges()}")
        else:
            print(f"  警告: 第 {period_idx} 期不存在")
    
    print("\n网络结构图生成完成！")
    print("保存位置: 网络结构图/")
    
    # -------------------------------------------------------------------------
    # 第五阶段：生成可视化图片
    # -------------------------------------------------------------------------
    if ENABLE_VISUALIZATION:
        print("\n[阶段5] 生成可视化图片...")
        print("这可能需要几分钟时间，请耐心等待...\n")
        
        vis_dir = 'visualizations_v2'
        os.makedirs(vis_dir, exist_ok=True)
        
        try:
            # 1. 生成生态系数可视化
            print("  [1/4] 生成生态系数网络可视化...")
            visualize_all_periods(G_list, E_values_all_periods, node_type_dict,
                                 node_to_idx, all_nodes, output_dir=vis_dir)
            
            # 2. 生成生态系数演化曲线
            print("  [2/4] 生成生态系数演化曲线...")
            evolution_path = os.path.join(vis_dir, 'E_evolution_top10.png')
            plot_E_evolution(E_values_all_periods, node_to_idx, all_nodes, 
                           node_type_dict, top_n=10, save_path=evolution_path)
            
            # 3. 生成PageRank网络可视化
            print("  [3/4] 生成PageRank网络可视化...")
            pgr_dir = 'visualizations_pagerank'
            os.makedirs(pgr_dir, exist_ok=True)
            visualize_all_periods_pagerank(G_list, pgr_values_all_periods, node_type_dict,
                                          node_to_idx, all_nodes, output_dir=pgr_dir)
            
            # 4. 生成PageRank演化曲线
            print("  [4/4] 生成PageRank演化曲线...")
            pgr_evolution_path = os.path.join(pgr_dir, 'PageRank_evolution_top10.png')
            plot_pagerank_evolution(pgr_values_all_periods, node_to_idx, all_nodes,
                                   node_type_dict, top_n=10, save_path=pgr_evolution_path)
            
            print("\n" + "=" * 80)
            print("所有可视化图片已生成！")
            print(f"\n生态系数可视化:")
            print(f"  位置: {vis_dir}/")
            print(f"  - network_period_00.png ~ network_period_49.png: 50期网络+生态系数Top5")
            print(f"  - E_evolution_top10.png: Top10节点生态系数演化曲线")
            print(f"\nPageRank可视化:")
            print(f"  位置: {pgr_dir}/")
            print(f"  - pagerank_period_00.png ~ pagerank_period_49.png: 50期网络+PageRank Top5")
            print(f"  - PageRank_evolution_top10.png: Top10节点PageRank演化曲线")
            print("=" * 80)
            
        except Exception as e:
            print("\n" + "=" * 80)
            print(f"⚠️ 可视化过程出现错误: {e}")
            print("实验数据已正常保存，只是可视化失败。")
            print("建议：检查matplotlib是否正确安装")
            print("=" * 80)
    else:
        print("\n[阶段4] 跳过可视化（ENABLE_VISUALIZATION = False）")


# ============================================================================
# 程序入口
# ============================================================================

if __name__ == "__main__":
    main()

