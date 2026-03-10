import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from C_R import C_RCBC,C_RCCC,C_RCDC,top_n_largest_with_indices,replace_zeros_with_min
plt.rc('font', family='SimHei')
import networkx as nx
import random
from collections import defaultdict

def count_unique_degrees(G):
    """
    统计网络中有多少种不同的度。

    参数:
    G - 图（无向图或有向图）

    返回:
    unique_degrees_count - 不同度的数量
    unique_degrees - 所有不同度的列表
    """
    # 获取所有节点的度
    node_degrees = [degree for _, degree in G.degree()]

    # 提取唯一度值
    unique_degrees = set(node_degrees)

    # 计算不同度的数量
    unique_degrees_count = len(unique_degrees)

    return unique_degrees_count, sorted(unique_degrees)

def compute_degree_distribution_and_group_nodes(G):
    """
    计算图中所有节点的度分布，并按照度分组节点。

    参数:
    G - 无向加权图

    返回:
    degree_distribution - 度分布字典 {度: 节点数量}
    degree_groups - 度分组字典 {度: [节点列表]}
    """
    degree_distribution = defaultdict(int)
    degree_groups = defaultdict(list)

    for node, degree in G.degree():
        degree_distribution[degree] += 1
        degree_groups[degree].append(node)

    return degree_distribution, degree_groups
# 生成无标度网络
n = 200  # 节点数
m = 5  # 每个新节点连接的边数
p = 0.1  # 增加三角形闭合的概率
seed = 40
# 创建图的列表
graph_list = []
G_list = []
# 创建矩阵的列表
matrix_list = []

for i in range(20):  # 假设创建几个个图
    # 创建无标度图
    G = nx.powerlaw_cluster_graph(n, m, p, seed=seed)
    G.remove_edges_from(nx.selfloop_edges(G))# 节点数逐渐增加
    graph_list.append(G)

for G in graph_list:
    degree_distribution, degree_groups = compute_degree_distribution_and_group_nodes(G)
    d = dict(nx.degree(G))
    d_list = list(d.values())
    unique_degrees_count, unique_degrees = count_unique_degrees(G)
    G_0_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                tmp = min(unique_degrees.index(d_list[i]), unique_degrees.index(d_list[j]))
                if tmp!=0:
                    G_0_matrix[i, j] = random.randint(2 ** tmp, 2 ** (tmp + 1))
            else:G_0_matrix[i, j] = 0
    matrix_list.append(G_0_matrix)

for M in matrix_list:
    G = nx.from_numpy_array(M, create_using=nx.DiGraph)
    G_list.append(G)

d = dict(nx.degree(graph_list[0]))  # 用最早生成的无标度网络的度分布对lmb0初始化
d_list = list(d.values())
unique_degrees_count, unique_degrees = count_unique_degrees(G)

lmb_0_matrix = np.zeros((n, n))
# 建立lmb初始值的矩阵,按照无标度的幂律分布现象进行设置，这个设置为度之比
for i in range(n):
    for j in range(n):
        lmb_0_matrix[i, j] = float(d_list[i]) / float(d_list[j])  # 根据你的需求修改填充值

graphs =  G_list

#使用第一期的数据作为第零期初始化生态系数E和初期输入量Q_input
pgr = nx.pagerank(G_list[0],weight='weight')
pgr = dict(sorted(pgr.items())) #存好初始状态的pagerank中心度
E_0 = list(pgr.values())

Q_0_matrix = nx.adjacency_matrix(G_list[0], weight='weight').todense()
W_0_matrix = nx.adjacency_matrix(G_list[0], weight='weight').todense()
Q_0_out = np.sum(Q_0_matrix, axis=1)
Q_0_in = np.sum(Q_0_matrix, axis=0)#这是我们需要的Q_i,这个是按列的
S_0 = []
for i in range(len(Q_0_in)):
    S_0.append(Q_0_in[i] + Q_0_in[i])

# 把q矩阵取倒数用于计算最短路径
def inverse(n, G):
    for i in range(n):
        for j in range(n):
            if G[i][j] != 0:
                G[i][j] = 1 / G[i][j]
    return G

W_0_matrix = inverse(n, Q_0_matrix)

G_in = nx.from_numpy_array(W_0_matrix, create_using=nx.DiGraph)
G = nx.from_numpy_array(Q_0_matrix, create_using=nx.DiGraph)
pagerank = nx.pagerank(G, weight='weight')
E_0 = {node: centrality for node, centrality in pagerank.items()}
E_0_list=list(E_0.values())

graphs_4 = G_list[1:]
E_last = E_0_list
lmb_last = lmb_0_matrix
Q_ij_matrix_last = Q_0_matrix
#Q_ij_matrix = np.zeros((161, 161))
Q_in_last = Q_0_in
lmb_matrix = np.zeros((n, n))
delta = 0.8 #淘汰系数
for g in graphs_4:
    W_ij_matrix = nx.adjacency_matrix(g, weight='weight').todense()
    for i in range(len(Q_in_last)): #先更新每期开始时的lmb
        for j in range(len(Q_in_last)):
            if Q_in_last[j] !=  0:
                lmb_matrix[i,j] = W_ij_matrix[i,j] / Q_in_last[j]
    Q_ij_matrix = Q_ij_matrix_last * delta + W_ij_matrix
    Q_out = np.sum(Q_ij_matrix, axis=1) #计算行的和
    Q_in = np.sum(Q_ij_matrix, axis=0) #计算列的和,累计的数据资源
    Q_t_in = np.sum(W_ij_matrix, axis=0) #表示增量的情况
    lmb_in = np.sum(lmb_matrix, axis=0)
    lmb_out = np.sum(lmb_matrix, axis=1)
    S = Q_in + Q_out
    inverse_matrix = inverse(n,Q_ij_matrix_last)
    G_Q = nx.from_numpy_array(Q_ij_matrix, create_using=nx.DiGraph)
    G_inverse = nx.from_numpy_array(inverse_matrix, create_using=nx.DiGraph)
    RCBC_t = C_RCBC(G_inverse,E_last)
    RCCC_t = C_RCCC(G_inverse,E_last)
    RCDC_t = C_RCDC(G_inverse,E_last)
    E_now = [0]*n
    for i in range(len(E_now)):
        if lmb_out[i] != 0:
            sum_lmb_in = 0
            for j in range(n):
                sum_lmb_in += lmb_last[j, i] * E_last[j]
            E_now[i] = (Q_t_in[i]/sum(Q_in))*2*RCBC_t[i]*RCCC_t[i]*RCDC_t[i]*sum_lmb_in/(lmb_out[i]*E_last[i])  #这里除0了，找一下哪里是0
        else:
            E_now[i] = 0.0
    E_now=replace_zeros_with_min(E_now)


        #print('本轮第',i,'次迭代的数据类型',type(E_now))
        #E_now[i] =  E_now[i]*sum_lmb_in
    #print(E_now)
    pgr_Q = nx.pagerank(G_Q, weight='weight')
    top_values_E, top_indices_E = top_n_largest_with_indices(E_now, 10)
    top_values_Q, top_indices_Q = top_n_largest_with_indices(Q_t_in, 10)
    top_values_pgr, top_indices_pgr = top_n_largest_with_indices(pgr_Q, 10)
    print("本轮生态系数E最大的 10 个节点:", top_values_E)
    print("对应的索引:", top_indices_E)
    print("本轮累计数字资源Q最大的 10 个节点:", top_values_Q)
    print("对应的索引:", top_indices_Q)
    print("本轮累计数字资源Q最大的 10 个节点:", top_values_pgr)
    print("对应的索引:", top_indices_pgr)
    print('本期结束/n')
    #更新一下t-1期数据
    E_last = E_now
    lmb_last = lmb_matrix
    Q_ij_matrix_last = Q_ij_matrix
    Q_in_last = Q_in