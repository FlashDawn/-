"""
Generate network structure plots for specific periods
Show dynamic network construction results without ecological coefficients and PageRank values
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import os
from stream_graph import create_weighted_graph

# Node type colors and labels
TYPE_COLORS = ['red', 'teal', 'blue', 'orange', 'lightgreen']
TYPE_LABELS = ['Core', 'Hub', 'Bridge', 'Supplier', 'Consumer']

def create_layered_layout(G, node_type_dict):
    """Create layered layout"""
    pos = {}
    
    # Arrange nodes by type in layers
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
    
    # Assign positions for each node
    for node_type, nodes in nodes_by_type.items():
        for i, node in enumerate(nodes):
            x = node_type * 3.0  # Layer spacing 3.0
            y = (i % 10) * 0.5   # Vertical arrangement within layer
            pos[node] = (x, y)
    
    return pos

def visualize_network_structure(G, period_idx, phase_info=None):
    """
    可视化网络结构（纯结构，无数值）
    
    参数:
        G: NetworkX图
        period_idx: 期数
        phase_info: 阶段信息（可选）
    """
    # 根据节点数量动态调整图片大小
    num_nodes = len(G.nodes())
    
    if num_nodes <= 30:
        fig_height = 10
    elif num_nodes <= 60:
        fig_height = 12
    else:
        fig_height = 14
    
    fig, ax = plt.subplots(figsize=(18, fig_height))
    
    # 创建分层布局
    pos = create_layered_layout(G, {})
    
    # 准备节点颜色和大小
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
        
        node_colors.append(TYPE_COLORS[node_type])
        node_sizes.append(400)  # 统一大小
    
    # 绘制边
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.8, 
                          edge_color='gray', arrows=True, 
                          arrowsize=15, ax=ax)
    
    # 绘制节点
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                          node_size=node_sizes, alpha=0.8, ax=ax)
    
    # 绘制节点标签（只显示节点名，不显示数值）
    node_labels = {node: node for node in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=node_labels, 
                           font_size=8, font_weight='bold', ax=ax)
    
    # 设置坐标轴范围
    ax.set_xlim(-1, 13)
    ax.set_ylim(-5, 5)
    
    # 添加类型分隔线和标签
    for i in range(5):
        x = i * 3.0
        ax.axvline(x=x, color='lightgray', linestyle='--', linewidth=1, alpha=0.5)
        ax.text(x, 4.5, TYPE_LABELS[i], fontsize=12, fontweight='bold',
               ha='center', va='bottom')
    
    # 添加图例
    legend_elements = []
    
    # 类型图例
    for type_idx, label in enumerate(TYPE_LABELS):
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                        markerfacecolor=TYPE_COLORS[type_idx], 
                                        markersize=10, label=label))
    
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10, 
             framealpha=0.9, bbox_to_anchor=(1.15, 1))
    
    # 设置标题
    title = f"第 {period_idx} 期网络结构"
    if phase_info:
        title += f" ({phase_info})"
    
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # 添加统计信息
    stats_text = f"节点数: {G.number_of_nodes()}, 边数: {G.number_of_edges()}"
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 保存图片
    os.makedirs("网络结构图", exist_ok=True)
    save_path = f"网络结构图/network_structure_period_{period_idx:02d}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  已保存网络结构图: {save_path}")
    return save_path

def main():
    """主函数"""
    print("=" * 80)
    print("生成指定期数的网络结构图")
    print("=" * 80)
    
    # 重置动态网络生成器
    import stream_graph
    stream_graph._generator = None
    stream_graph._network_sequence = None
    stream_graph._current_index = 0
    
    # 生成50个网络
    print("\n生成50个网络...")
    networks = []
    for i in range(50):
        G, layers, weights = create_weighted_graph()
        networks.append(G)
        if (i + 1) % 10 == 0:
            print(f"  已生成 {i + 1}/50 个网络")
    
    # 确定要生成的期数
    target_periods = [0, 14, 34, 49]
    
    # 确定每个期数对应的阶段
    phase_info = {
        0: "孵化期开始",
        14: "孵化期结束", 
        34: "成长期结束",
        49: "成熟期结束"
    }
    
    print(f"\n生成指定期数的网络结构图...")
    
    for period_idx in target_periods:
        if period_idx < len(networks):
            G = networks[period_idx]
            info = phase_info.get(period_idx, "")
            save_path = visualize_network_structure(G, period_idx, info)
            
            # 输出统计信息
            print(f"第 {period_idx} 期: {G.number_of_nodes()} 个节点, {G.number_of_edges()} 条边")
        else:
            print(f"警告: 第 {period_idx} 期不存在")
    
    print("\n" + "=" * 80)
    print("所有网络结构图已生成完成！")
    print("保存位置: 网络结构图/")
    print("=" * 80)

if __name__ == "__main__":
    main()
