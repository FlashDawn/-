import networkx as nx


def analyze_and_sort_weighted_digraph(G):
    """
    分析一个加权有向图，计算：
    1. 每个节点三种最大路径权值（源点、汇点、中介点）的平均值，并按平均值从大到小排序
    2. 全局权值最大的路径及其包含的节点

    :param G: 一个加权有向图 (networkx.DiGraph)
    :return: (排序后的节点平均值列表, 全局最大路径信息)
    """
    # 获取所有简单路径
    all_paths = []
    for source in G.nodes:
        for target in G.nodes:
            if source != target and nx.has_path(G, source, target):
                paths = list(nx.all_simple_paths(G, source, target))
                all_paths.extend(paths)

    # 初始化结果存储
    num_nodes = len(G.nodes)
    source_max_weights = [0] * num_nodes
    sink_max_weights = [0] * num_nodes
    intermediate_max_weights = [0] * num_nodes
    global_max_path = [0, []]

    # 遍历所有路径，分析权值
    for path in all_paths:
        weight_sum = sum(G[path[i]][path[i + 1]]['weight'] for i in range(len(path) - 1))

        # 更新全局最大路径
        if weight_sum > global_max_path[0]:
            global_max_path = [weight_sum, path]

        # 更新每个节点的最大权值记录
        for i, node in enumerate(path):
            if i == 0:
                # 源点
                source_max_weights[node] = max(source_max_weights[node], weight_sum)
            elif i == len(path) - 1:
                # 汇点
                sink_max_weights[node] = max(sink_max_weights[node], weight_sum)
            else:
                # 中介点
                intermediate_max_weights[node] = max(intermediate_max_weights[node], weight_sum)

    # 计算每个节点的三种权值的平均值
    avg_weights = [
        (node, (source_max_weights[node] + sink_max_weights[node] + intermediate_max_weights[node]) / 3)
        for node in range(num_nodes)
    ]

    # 按平均值从大到小排序
    avg_weights_sorted = sorted(avg_weights, key=lambda x: x[1], reverse=True)

    #返回结果
    return  avg_weights_sorted,global_max_path
