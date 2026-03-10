import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rc('font', family='SimHei')
import networkx as nx
from C_R import C_RCBC,C_RCCC,C_RCDC,top_n_largest_with_indices,replace_zeros_with_min
import random

# 读取CSV文件
df_2000 = pd.read_csv('./dataset/2000.csv', header=0)  # 第一行作为列名
df_2005 = pd.read_csv('./dataset/2005.csv', header=0)
df_2010 = pd.read_csv('./dataset/2010.csv', header=0)
df_2015 = pd.read_csv('./dataset/2015.csv', header=0)
df_2018 = pd.read_csv('./dataset/2018.csv', header=0)
# 创建一个有向图
G_2000 = nx.DiGraph()
G_2005 = nx.DiGraph()
G_2010 = nx.DiGraph()
G_2015 = nx.DiGraph()
G_2018 = nx.DiGraph()
# 将DataFrame中的每一行转换为图中的一条边
# 第一列是出发节点，第二列是接收节点，第三列是边权
for _, row in df_2000.iterrows():
    source = row[0]  # 出发节点
    target = row[1]  # 接收节点
    weight = row[2]  # 边权
    G_2000.add_edge(source, target, weight=weight)

for _, row in df_2005.iterrows():
    source = row[0]  # 出发节点
    target = row[1]  # 接收节点
    weight = row[2]  # 边权
    G_2005.add_edge(source, target, weight=weight)

for _, row in df_2010.iterrows():
    source = row[0]  # 出发节点
    target = row[1]  # 接收节点
    weight = row[2]  # 边权
    G_2010.add_edge(source, target, weight=weight)

for _, row in df_2015.iterrows():
    source = row[0]  # 出发节点
    target = row[1]  # 接收节点
    weight = row[2]  # 边权
    G_2015.add_edge(source, target, weight=weight)

for _, row in df_2018.iterrows():
    source = row[0]  # 出发节点
    target = row[1]  # 接收节点
    weight = row[2]  # 边权
    G_2018.add_edge(source, target, weight=weight)

graphs = [G_2000, G_2005, G_2010, G_2015, G_2018]

#使用第一期的数据作为第零期初始化生态系数E和初期输入量Q_input
pgr = nx.pagerank(G_2000,weight='weight')
pgr = dict(sorted(pgr.items())) #存好初始状态的pagerank中心度
E_0 = list(pgr.values())
#假设认为现在这个贸易网络中国家体量越大所产生的共生系数水平越高因此，因此认为整个网络初始的共生系数水平可视为GDP之比
df_gdp = pd.read_csv('./dataset/GDP.csv', usecols=[0, 2], index_col=0,header = None) #使用2000年的gdp来模拟共生系数水平
df_gdp.columns = ['Value']
gdp = df_gdp['Value'].tolist()
# 生成161x161的初值为0的矩阵
lmb_0_matrix = np.zeros((161, 161))

# 建立lmb初始值的矩阵
for i in range(161):
    for j in range(161):
        lmb_0_matrix[i, j] =float(gdp[i]) / float(gdp[j])  # 根据你的需求修改填充值
Q_0_matrix = nx.adjacency_matrix(G_2000, weight='weight').todense()
W_0_matrix = nx.adjacency_matrix(G_2000, weight='weight').todense()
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


W_0_matrix = inverse(len(G_2000.nodes()), Q_0_matrix)

G_in = nx.from_numpy_array(W_0_matrix, create_using=nx.DiGraph)
G = nx.from_numpy_array(Q_0_matrix, create_using=nx.DiGraph)
pagerank = nx.pagerank(G, weight='weight')
E_0 = {node: centrality for node, centrality in pagerank.items()}
E_0_list=list(E_0.values())

#2000年的初期数据已经拿去喂鱼了迭代从第二期开始
graphs_4 = [G_2005, G_2010, G_2015, G_2018]
E_last = E_0_list
lmb_last = lmb_0_matrix
Q_ij_matrix_last = Q_0_matrix
#Q_ij_matrix = np.zeros((161, 161))
Q_in_last = Q_0_in
lmb_matrix = np.zeros((161, 161))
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
    inverse_matrix = inverse(len(G_2000.nodes()),Q_ij_matrix_last)
    G_Q = nx.from_numpy_array(Q_ij_matrix, create_using=nx.DiGraph)
    G_inverse = nx.from_numpy_array(inverse_matrix, create_using=nx.DiGraph)
    RCBC_t = C_RCBC(G_inverse,E_last)
    RCCC_t = C_RCCC(G_inverse,E_last)
    RCDC_t = C_RCDC(G_inverse,E_last)
    E_now = [0]*len(G_2000.nodes())
    for i in range(len(E_now)):
        if lmb_out[i] != 0:
            sum_lmb_in = 0
            for j in range(len(G_2000.nodes())):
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





