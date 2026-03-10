"""
动态网络生成器 - 适用于生态系数模型

特点：
1. 网络分阶段演化（孵化期、成长期、成熟期）
2. 节点数量逐渐增长
3. 网络结构连续变化
4. 资源流动模拟
5. 保持时间连续性
"""

import networkx as nx
import numpy as np
from collections import defaultdict

# 设置随机种子
np.random.seed(42)

# ============================================================================
# 全局配置
# ============================================================================

# 网络生命周期阶段定义
PHASES = [
    ("incubation", 15),   # 孵化期：15个时间步
    ("growth", 20),       # 成长期：20个时间步
    ("maturity", 15)      # 成熟期：15个时间步
]

# 每个阶段的目标节点数（5种类型）
TARGETS_BY_PHASE = {
    "incubation": np.array([5, 3, 3, 2, 2]),      # 总共24个节点
    "growth":     np.array([15, 8, 8, 10, 10]),  # 总共65个节点
    "maturity":   np.array([20, 10, 10, 15, 40])  # 总共100个节点
}

# 节点类型标签
ACTOR_LABELS = ["Core", "Hub", "Bridge", "Supplier", "Consumer"]

# 基础转移偏好矩阵（定义节点间的连接倾向）
# 行：源节点类型，列：目标节点类型
BASE_TRANSFER_PREF = np.array([
    [0.0, 0.7, 0.2, 0.0, 0.0],  # Core -> Hub(70%), Bridge(20%), Supplier(10%)
    [0.0, 0.0, 0.8, 0.1, 0.1],  # Hub -> Core(10%), Bridge(60%), Supplier(20%), Consumer(10%)
    [0.0, 0.0, 0.0, 0.9, 0.1],  # Bridge -> Hub(10%), Supplier(60%), Consumer(30%)
    [0.0, 0.0, 0.0, 0.0, 1.0],  # Supplier -> Bridge(10%), Consumer(90%)
    [0.0, 0.0, 0.0, 0.0, 0.0],  # Consumer -> 无出边
])

# 资源流动参数
INJECTION_RATE = 1.0      # 每个Core节点每期注入的资源量
FLOW_FRACTION = 0.6       # 每次转移的资源比例
VALUE_MULTIPLIER = np.array([1.00, 1.05, 1.10, 1.20, 1.00])  # 各类型节点的资源增值系数


# ============================================================================
# 网络生成器类
# ============================================================================

class DynamicNetworkGenerator:
    """动态网络生成器"""
    
    def __init__(self, phases=PHASES, targets=TARGETS_BY_PHASE, 
                 transfer_pref=BASE_TRANSFER_PREF, seed=42):
        """
        初始化网络生成器
        
        参数:
            phases: 阶段定义列表 [(阶段名, 持续时间), ...]
            targets: 各阶段目标节点数 {阶段名: [type0数量, type1数量, ...]}
            transfer_pref: 转移偏好矩阵
            seed: 随机种子
        """
        self.phases = phases
        self.targets = targets
        self.transfer_pref = transfer_pref
        self.actor_labels = ACTOR_LABELS
        self.num_types = len(self.actor_labels)
        
        np.random.seed(seed)
        
        # 初始化网络
        self.G = nx.DiGraph()
        self.node_type = {}
        self.node_value = defaultdict(float)
        self.node_flow_in = defaultdict(float)
        self.nodes_by_type = {i: [] for i in range(self.num_types)}
        
        # 历史记录
        self.history = []
        self.current_timestep = 0
        
    def add_nodes_of_type(self, type_idx, count):
        """添加指定类型的节点"""
        new_ids = []
        start_id = len(self.nodes_by_type[type_idx])
        
        for i in range(count):
            # 生成唯一节点ID
            nid = f"{self.actor_labels[type_idx][:3]}_{start_id + i}"
            self.G.add_node(nid)
            self.node_type[nid] = type_idx
            new_ids.append(nid)
        
        return new_ids
    
    def grow_to_targets(self, current_phase, step_in_phase, phase_duration):
        """根据当前阶段逐步增长节点数量"""
        current_counts = np.array([len(self.nodes_by_type[i]) for i in range(self.num_types)])
        target = self.targets[current_phase]
        
        # 计算当前进度
        progress = (step_in_phase + 1) / phase_duration
        
        # 线性插值计算期望节点数
        desired = np.ceil(current_counts + (target - current_counts) * progress).astype(int)
        
        # 添加新节点
        for i in range(self.num_types):
            need = desired[i] - len(self.nodes_by_type[i])
            if need > 0:
                new_nodes = self.add_nodes_of_type(i, need)
                self.nodes_by_type[i].extend(new_nodes)
    
    def refresh_edges(self):
        """刷新网络边（保持部分旧边，添加新边）"""
        # 保留一部分旧边（增加连续性）
        old_edges = list(self.G.edges(data=True))
        keep_prob = 0.7  # 保留70%的旧边
        
        # 移除所有边
        self.G.remove_edges_from(list(self.G.edges()))
        
        # 恢复部分旧边
        for u, v, data in old_edges:
            if np.random.random() < keep_prob and self.G.has_node(u) and self.G.has_node(v):
                self.G.add_edge(u, v, weight=data['weight'])
        
        # 为每个节点添加新边
        for u in self.G.nodes():
            t_from = self.node_type[u]
            pref = self.transfer_pref[t_from].copy()
            
            # 归一化偏好
            s = pref.sum()
            if s <= 0:
                continue
            pref = pref / s
            
            # 找到非零偏好的目标类型
            nonzero_idx = np.where(pref > 0)[0]
            if len(nonzero_idx) == 0:
                continue
            
            # 随机选择连接数量（1-2条边）
            k = np.random.choice([1, 2], p=[0.6, 0.4])
            k = min(k, len(nonzero_idx))
            
            # 选择目标类型
            chosen_types = np.random.choice(
                nonzero_idx, 
                size=k, 
                replace=False, 
                p=pref[nonzero_idx] / pref[nonzero_idx].sum()
            )
            
            # 为每个目标类型选择具体节点
            for tt in chosen_types:
                candidates = self.nodes_by_type.get(tt, [])
                if len(candidates) == 0:
                    continue
                
                v = np.random.choice(candidates)
                
                # 避免重复边
                if not self.G.has_edge(u, v):
                    # 初始权重基于节点价值
                    weight = max(1.0, self.node_value[u] * 0.1 + np.random.uniform(0.5, 1.5))
                    self.G.add_edge(u, v, weight=weight)
    
    def simulate_flow(self):
        """模拟资源流动"""
        total_flow = 0.0
        
        # 第一步：Core节点注入资源
        for n in self.nodes_by_type[0]:  # Core节点
            injected = INJECTION_RATE * (1.0 + 0.1 * np.random.randn())
            injected = max(0, injected)
            
            self.node_value[n] += injected
            self.node_flow_in[n] += injected
            
            # 向邻居转移资源
            outs = list(self.G.out_edges(n))
            if len(outs) > 0:
                per_edge = (injected * FLOW_FRACTION) / len(outs)
                for (_, v) in outs:
                    mult = VALUE_MULTIPLIER[self.node_type[v]]
                    transfer = per_edge * mult
                    self.node_value[v] += transfer
                    self.node_flow_in[v] += per_edge
                    total_flow += per_edge
        
        # 第二步：其他节点处理和转移资源
        for u in list(self.G.nodes()):
            if self.node_type[u] == 0:  # 跳过Core节点
                continue
            
            # 处理当前节点的资源
            process_amount = self.node_value[u] * np.random.uniform(0.01, 0.05)
            
            outs = list(self.G.out_edges(u))
            if len(outs) > 0 and process_amount > 0:
                per_edge = (process_amount * FLOW_FRACTION) / len(outs)
                for (_, v) in outs:
                    mult = VALUE_MULTIPLIER[self.node_type[v]]
                    transfer = per_edge * mult
                    self.node_value[v] += transfer
                    self.node_flow_in[v] += per_edge
                    total_flow += per_edge
        
        return total_flow
    
    def step(self, phase_name, step_in_phase, phase_duration):
        """执行一个时间步"""
        # 1. 增长节点
        self.grow_to_targets(phase_name, step_in_phase, phase_duration)
        
        # 2. 刷新边
        self.refresh_edges()
        
        # 3. 模拟资源流动
        total_flow = self.simulate_flow()
        
        # 4. 记录历史
        total_value = sum(self.node_value.values())
        self.history.append({
            'timestep': self.current_timestep,
            'phase': phase_name,
            'num_nodes': self.G.number_of_nodes(),
            'num_edges': self.G.number_of_edges(),
            'total_flow': total_flow,
            'total_value': total_value
        })
        
        self.current_timestep += 1
        
        return self.G.copy()
    
    def generate_sequence(self):
        """生成完整的网络序列"""
        networks = []
        
        phase_idx = 0
        step_in_phase = 0
        
        for phase_name, duration in self.phases:
            for step in range(duration):
                G_snapshot = self.step(phase_name, step, duration)
                networks.append(G_snapshot)
                step_in_phase += 1
            
            step_in_phase = 0
            phase_idx += 1
        
        return networks
    
    def get_statistics(self):
        """获取网络统计信息"""
        return {
            'total_timesteps': self.current_timestep,
            'final_nodes': self.G.number_of_nodes(),
            'final_edges': self.G.number_of_edges(),
            'nodes_by_type': {self.actor_labels[i]: len(self.nodes_by_type[i]) 
                             for i in range(self.num_types)},
            'history': self.history
        }


# ============================================================================
# 兼容旧接口的函数
# ============================================================================

_generator = None
_network_sequence = None
_current_index = 0

def create_weighted_graph():
    """
    生成一个加权有向图（兼容旧接口）
    
    返回:
        G: NetworkX有向图
        layers: 节点分层（按类型）
        weights: 节点权重字典
    """
    global _generator, _network_sequence, _current_index
    
    # 第一次调用时初始化
    if _generator is None:
        _generator = DynamicNetworkGenerator()
        _network_sequence = _generator.generate_sequence()
        _current_index = 0
    
    # 返回序列中的下一个网络
    if _current_index < len(_network_sequence):
        G = _network_sequence[_current_index]
        _current_index += 1
    else:
        # 如果序列用完，重新生成
        _generator = DynamicNetworkGenerator()
        _network_sequence = _generator.generate_sequence()
        _current_index = 0
        G = _network_sequence[_current_index]
        _current_index += 1
    
    # 构造layers（按节点类型分组）
    layers = []
    for i in range(len(ACTOR_LABELS)):
        layer_nodes = [n for n in G.nodes() if _generator.node_type.get(n, 0) == i]
        if layer_nodes:
            layers.append(layer_nodes)
    
    # 构造weights（使用节点的累积价值）
    weights = {n: max(1.0, _generator.node_value.get(n, 1.0)) for n in G.nodes()}
    
    return G, layers, weights


def find_maximum_flow(graph, layers, weights):
    """
    计算最大流（保留原有接口）
    
    参数:
        graph: NetworkX图
        layers: 节点分层
        weights: 节点权重
    
    返回:
        包含最大流信息的字典
    """
    G = graph.copy()
    super_source = "super_source"
    super_sink = "super_sink"
    
    G.add_node(super_source)
    G.add_node(super_sink)
    
    # 连接超级源点到第一层
    if len(layers) > 0:
        for node in layers[0]:
            G.add_edge(super_source, node, capacity=weights.get(node, 1.0))
    
    # 连接最后一层到超级汇点
    if len(layers) > 0:
        for node in layers[-1]:
            G.add_edge(node, super_sink, capacity=weights.get(node, 1.0))
    
    # 计算最大流
    try:
        flow_value, flow_dict = nx.maximum_flow(G, super_source, super_sink)
    except:
        flow_value = 0
        flow_dict = {}
    
    # 提取流边
    flow_edges = []
    for u in flow_dict:
        for v in flow_dict[u]:
            if flow_dict[u][v] > 0 and u != super_source and v != super_sink:
                flow_edges.append((u, v, flow_dict[u][v]))
    
    # 找出流经的节点
    source_nodes = [node for node in layers[0] if flow_dict.get(super_source, {}).get(node, 0) > 0] if len(layers) > 0 else []
    sink_nodes = [node for node in layers[-1] if flow_dict.get(node, {}).get(super_sink, 0) > 0] if len(layers) > 0 else []
    all_flow_nodes = {u for u, v, _ in flow_edges} | {v for u, v, _ in flow_edges}
    
    return {
        "max_flow_value": flow_value,
        "source_nodes": source_nodes,
        "sink_nodes": sink_nodes,
        "all_flow_nodes": all_flow_nodes,
        "flow_edges": flow_edges,
    }


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    print("测试动态网络生成器...")
    
    # 创建生成器
    generator = DynamicNetworkGenerator()
    
    # 生成网络序列
    networks = generator.generate_sequence()
    
    print(f"\n生成了 {len(networks)} 个网络")
    print(f"最终网络: {networks[-1].number_of_nodes()} 个节点, {networks[-1].number_of_edges()} 条边")
    
    # 显示统计信息
    stats = generator.get_statistics()
    print(f"\n各类型节点数量: {stats['nodes_by_type']}")
    
    # 测试兼容接口
    print("\n测试兼容接口...")
    for i in range(3):
        G, layers, weights = create_weighted_graph()
        print(f"网络 {i+1}: {G.number_of_nodes()} 节点, {G.number_of_edges()} 边")
