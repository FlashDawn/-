import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rc('font', family='SimHei')
import networkx as nx
import random

def normalize(dict_N):
    """
    按比例归一化绝对中介中心度，使得所有值之和为 1。
    :param betweenness_centrality: 原始的绝对中介中心度字典
    :return: 归一化后的绝对中介中心度字典
    """
    total_betweenness = sum(dict_N.values())
    # 避免除以零的情况
    if total_betweenness == 0:
        return dict_N  # 如果所有中介中心度都为零，无需归一化
    # 归一化
    normalized_betweenness = {
        node: value / total_betweenness
        for node, value in dict_N.items()
    }
    return normalized_betweenness

def C_RCBC(G, E_list):
    """
    计算有向加权图中每个节点的绝对中介中心度（Betweenness Centrality）。
    :param G: NetworkX 有向加权图
    :return: 一个字典，键为节点，值为节点的绝对中介中心度
    """
    betweenness_centrality = {node: 0 for node in G.nodes()}

    # 对于图中的每一对节点 s 和 t，计算它们之间的最短路径
    for s in G.nodes():
        # 获取从节点 s 到所有其他节点的最短路径
        for t in G.nodes():
            if s != t:
                try:
                    # 检查是否存在从 s 到 t 的最短路径
                    paths = list(nx.all_shortest_paths(G, source=s, target=t, weight='weight'))

                    # 对于每条最短路径，统计节点 v 是否在路径中
                    for path in paths:
                        for node in path:
                            if node != s and node != t:  # 排除源节点和目标节点
                                betweenness_centrality[node] += (E_list[s] * E_list[t]) / (
                                            max(E_list) * max(E_list))  # 经过该节点，中介中心度加 1
                except nx.NetworkXNoPath:
                    # 如果没有从 s 到 t 的路径，跳过此对节点
                    continue
    for key in betweenness_centrality:
        betweenness_centrality[key] = betweenness_centrality[key] * (max(E_list) * max(E_list))
    betweenness_centrality = normalize(betweenness_centrality)  # 可以认为在处理相对化的时候所除的东西就是一种归一化过程
    return betweenness_centrality

def C_RCDC(G,E_list): #计算RCDC
    RCDC=[]
    E_sum=sum(E_list)
    for i in range(len(E_list)):
        sum_ = 0
        for node in list(G[i]):
            sum_+=E_list[node]
        RCDC.append(sum_/(E_sum-E_list[i]))
    return RCDC


def C_RCCC(G, E_list):
    """
    计算有向加权图中每个节点的绝对接近中心度（Closeness Centrality）。
    :param G: NetworkX 有向加权图
    :return: 一个字典，键为节点，值为节点的绝对接近中心度
    """
    closeness_centrality = {}

    # 对于图中的每个节点，计算其到其他所有节点的最短路径
    for node in G.nodes():
        # 计算从当前节点到所有其他节点的最短路径长度
        total_distance = 0
        reachable_nodes = 0

        for target in G.nodes():
            if node != target:
                try:
                    # 获取节点 node 到 target 的最短路径长度，考虑边的权重
                    shortest_path_length = nx.shortest_path_length(G, source=node, target=target, weight='weight')
                    total_distance += shortest_path_length * E_list[target] / max(E_list)
                    reachable_nodes += 1
                except nx.NetworkXNoPath:
                    # 如果没有路径（不可达），跳过该节点对
                    continue

        # 计算接近中心度：倒数之和的倒数
        if total_distance > 0:  # 如果节点与其他节点有路径
            closeness_centrality[node] = reachable_nodes / total_distance
        else:
            closeness_centrality[node] = 0  # 如果节点没有其他可达节点，接近中心度为 0
    for key in closeness_centrality:
        closeness_centrality[key] = closeness_centrality[key] * max(E_list) / (sum(E_list) - E_list[key])
    closeness_centrality = normalize(closeness_centrality)

    return closeness_centrality


def top_n_largest_with_indices(lst, n=10):
    # 将列表转换为字典，键为索引，值为元素
    lst_dict = {i: lst[i] for i in range(len(lst))}

    # 对字典按值进行排序，取出前 n 个最大的元素
    sorted_items = sorted(lst_dict.items(), key=lambda x: x[1], reverse=True)[:n]

    # 提取排序后的值和索引
    values = [value for index, value in sorted_items]
    indices = [index for index, value in sorted_items]

    return values, indices


def replace_zeros_with_min(lst):
    # 找到非零的最小值
    non_zero_min = min(x for x in lst if x != 0.0)

    # 替换所有为0的元素为非零最小值
    return [non_zero_min if x == 0.0 else x for x in lst]