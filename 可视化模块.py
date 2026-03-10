"""
生态系数模型可视化模块

功能：
1. 展示每期的动态网络结构（按节点类型从左到右排列）
2. 标记每期生态系数Top 5节点
3. 生成高质量的PNG图片
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import numpy as np
from collections import defaultdict

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================================
# 配置参数
# ============================================================================

# 节点类型颜色映射
TYPE_COLORS = {
    0: '#FF6B6B',  # Core - 红色
    1: '#4ECDC4',  # Hub - 青色
    2: '#45B7D1',  # Bridge - 蓝色
    3: '#FFA07A',  # Supplier - 橙色
    4: '#98D8C8',  # Consumer - 绿色
}

# 节点类型标签
TYPE_LABELS = ["Core", "Hub", "Bridge", "Supplier", "Consumer"]

# Top节点的标记颜色
TOP_NODE_COLORS = ['#FFD700', '#C0C0C0', '#CD7F32', '#E6E6FA', '#F0E68C']  # 金银铜色系


# ============================================================================
# 布局函数：按类型从左到右排列
# ============================================================================

def create_layered_layout(G, node_type_dict, node_to_idx, all_nodes):
    """
    创建分层布局，按节点类型从左到右排列
    
    参数:
        G: NetworkX图
        node_type_dict: 节点类型字典 {node_name: type_idx}
        node_to_idx: 节点到索引的映射
        all_nodes: 所有节点列表
    
    返回:
        pos: 节点位置字典 {node: (x, y)}
    """
    pos = {}
    
    # 按类型分组节点
    nodes_by_type = defaultdict(list)
    for node in G.nodes():
        # 从节点名称推断类型
        node_name = str(node)
        if node_name.startswith('Cor'):  # Core
            node_type = 0
        elif node_name.startswith('Hub'):
            node_type = 1
        elif node_name.startswith('Bri'):  # Bridge
            node_type = 2
        elif node_name.startswith('Sup'):  # Supplier
            node_type = 3
        elif node_name.startswith('Con'):  # Consumer
            node_type = 4
        else:
            # 如果是数字节点，从node_type_dict获取
            if node in node_type_dict:
                node_type = node_type_dict[node]
            else:
                node_type = 0
        
        nodes_by_type[node_type].append(node)
    
    # 为每种类型的节点分配位置
    num_types = 5
    x_spacing = 3.0  # 类型之间的水平间距
    
    for type_idx in range(num_types):
        nodes = nodes_by_type[type_idx]
        if not nodes:
            continue
        
        # X坐标：根据类型
        x = type_idx * x_spacing
        
        # Y坐标：使用网格布局，避免过度拉伸
        num_nodes = len(nodes)
        
        if num_nodes == 1:
            y_positions = [0]
        elif num_nodes <= 10:
            # 少量节点：纵向排列
            y_positions = np.linspace(-2, 2, num_nodes)
        else:
            # 大量节点：使用网格布局
            # 计算网格行列数
            cols = max(1, int(np.ceil(np.sqrt(num_nodes / 2))))  # 列数
            rows = int(np.ceil(num_nodes / cols))  # 行数
            
            # 限制最大高度
            max_height = 4.0  # 最大纵向范围
            y_step = max_height / max(rows, 1)
            x_step = 0.3  # 横向微调
            
            y_positions = []
            for i in range(num_nodes):
                row = i // cols
                col = i % cols
                y = -max_height/2 + row * y_step
                x_offset = (col - cols/2) * x_step
                y_positions.append(y)
                # 更新x坐标（添加横向偏移）
                pos[nodes[i]] = (x + x_offset, y)
            
            continue  # 跳过下面的赋值
        
        for i, node in enumerate(nodes):
            pos[node] = (x, y_positions[i])
    
    return pos


# ============================================================================
# 主可视化函数
# ============================================================================

def visualize_network_with_top5(G, E_values, node_type_dict, node_to_idx, all_nodes,
                                  period_idx, save_path):
    """
    可视化网络结构并标记Top 5节点
    
    参数:
        G: NetworkX图
        E_values: 生态系数列表
        node_type_dict: 节点类型字典
        node_to_idx: 节点到索引的映射
        all_nodes: 所有节点列表
        period_idx: 当前期数
        save_path: 保存路径
    """
    # 根据节点数量动态调整图片大小
    num_nodes = len(G.nodes())
    
    # 计算合适的图片高度（避免过大）
    if num_nodes <= 30:
        fig_height = 10
    elif num_nodes <= 60:
        fig_height = 12
    else:
        fig_height = 14  # 最大高度限制
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(18, fig_height))
    
    # 创建分层布局
    pos = create_layered_layout(G, node_type_dict, node_to_idx, all_nodes)
    
    # 找出Top 5节点
    E_with_nodes = []
    for node in G.nodes():
        if node in node_to_idx:
            idx = node_to_idx[node]
            E_with_nodes.append((node, E_values[idx]))
        else:
            E_with_nodes.append((node, 0.0))
    
    E_with_nodes.sort(key=lambda x: x[1], reverse=True)
    top5_nodes = set([node for node, _ in E_with_nodes[:5]])
    
    # 准备节点颜色和大小
    node_colors = []
    node_sizes = []
    node_labels = {}
    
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
        
        # 如果是Top 5节点，使用金色
        if node in top5_nodes:
            rank = [n for n, _ in E_with_nodes].index(node)
            node_colors.append(TOP_NODE_COLORS[rank])
            node_sizes.append(1200)  # 更大
            # 添加标签（显示排名和生态系数）
            if node in node_to_idx:
                idx = node_to_idx[node]
                node_labels[node] = f"#{rank+1}\n{E_values[idx]:.4f}"
        else:
            node_colors.append(TYPE_COLORS[node_type])
            node_sizes.append(300)
    
    # 绘制边（较淡）
    nx.draw_networkx_edges(G, pos, alpha=0.2, width=0.5, 
                          edge_color='gray', arrows=True, 
                          arrowsize=10, ax=ax)
    
    # 绘制节点
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                          node_size=node_sizes, alpha=0.8, ax=ax)
    
    # 绘制Top 5节点的标签
    nx.draw_networkx_labels(G, pos, labels=node_labels, 
                           font_size=8, font_weight='bold', ax=ax)
    
    # 设置坐标轴范围（避免自动缩放导致图片过大）
    ax.set_xlim(-1, 13)  # X轴范围
    ax.set_ylim(-5, 5)   # Y轴范围（固定）
    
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
        legend_elements.append(mpatches.Patch(color=TYPE_COLORS[type_idx], 
                                             label=f'{label}'))
    
    # Top 5图例
    legend_elements.append(mpatches.Patch(color='white', label=''))  # 空行
    for i in range(5):
        legend_elements.append(mpatches.Patch(color=TOP_NODE_COLORS[i], 
                                             label=f'Top {i+1}'))
    
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    # 设置标题和信息
    num_nodes = len(G.nodes())
    num_edges = len(G.edges())
    top5_info = ', '.join([f"#{i+1}:{E_values[node_to_idx[n]]:.4f}" 
                          for i, (n, _) in enumerate(E_with_nodes[:5]) 
                          if n in node_to_idx])
    
    ax.set_title(f'第 {period_idx} 期动态网络结构与生态系数Top 5\n' + 
                f'节点数: {num_nodes}, 边数: {num_edges}\n' +
                f'Top 5生态系数: {top5_info}',
                fontsize=14, fontweight='bold', pad=20)
    
    ax.axis('off')
    
    # 保存图片（不使用tight_layout，避免尺寸问题）
    plt.savefig(save_path, dpi=120, bbox_inches='tight', pad_inches=0.5)
    plt.close()
    
    print(f"  已保存: {save_path}")


# ============================================================================
# 批量生成函数
# ============================================================================

def visualize_all_periods(G_list, E_values_all_periods, node_type_dict, 
                          node_to_idx, all_nodes, output_dir='visualizations_v2'):
    """
    为所有期生成可视化图片
    
    参数:
        G_list: 图列表
        E_values_all_periods: 所有期的生态系数
        node_type_dict: 节点类型字典
        node_to_idx: 节点到索引的映射
        all_nodes: 所有节点列表
        output_dir: 输出目录
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n开始生成 {len(G_list)} 期的可视化图片...")
    
    for period_idx, G in enumerate(G_list):
        # 使用对应期的生态系数
        E_values = E_values_all_periods[period_idx]
        
        # 生成文件名
        save_path = os.path.join(output_dir, f'network_period_{period_idx:02d}.png')
        
        # 生成可视化
        visualize_network_with_top5(G, E_values, node_type_dict, 
                                     node_to_idx, all_nodes,
                                     period_idx, save_path)
        
        # 每10期显示进度
        if (period_idx + 1) % 10 == 0:
            print(f"  已完成 {period_idx + 1}/{len(G_list)} 期")
    
    print(f"\n所有可视化图片已生成！位置: {output_dir}/")


# ============================================================================
# 附加可视化：生态系数演化曲线
# ============================================================================

def plot_E_evolution(E_values_all_periods, node_to_idx, all_nodes, node_type_dict, 
                     top_n=10, save_path=None):
    """
    绘制Top N节点的生态系数演化曲线
    
    参数:
        E_values_all_periods: 所有期的生态系数列表
        node_to_idx: 节点到索引的映射
        all_nodes: 所有节点列表
        node_type_dict: 节点类型字典
        top_n: 显示前N个节点
        save_path: 保存路径
    """
    # 找出总体Top N节点（按最后一期的生态系数）
    last_E = E_values_all_periods[-1]
    top_indices = sorted(range(len(last_E)), key=lambda i: last_E[i], reverse=True)[:top_n]
    
    # 创建索引到节点名的反向映射
    idx_to_node = {idx: node for node, idx in node_to_idx.items()}
    
    # 提取每个节点的时间序列
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # 为每条线使用不同的颜色和标记
    colors = plt.cm.tab10(np.linspace(0, 1, top_n))
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
    
    for rank, idx in enumerate(top_indices):
        E_series = [E_values[idx] for E_values in E_values_all_periods]
        
        # 获取节点名称和类型
        node_name = idx_to_node.get(idx, f"节点{idx}")
        node_type = node_type_dict.get(node_name, 0)
        type_label = TYPE_LABELS[node_type]
        
        # 构建图例标签：节点名 + 类型 + 排名 + 最终值
        final_value = last_E[idx]
        label = f'#{rank+1} {node_name} ({type_label}) - {final_value:.4f}'
        
        ax.plot(E_series, 
               marker=markers[rank % len(markers)], 
               markersize=5, 
               linewidth=2.5, 
               color=colors[rank],
               label=label, 
               alpha=0.85)
    
    ax.set_xlabel('期数', fontsize=13, fontweight='bold')
    ax.set_ylabel('生态系数', fontsize=13, fontweight='bold')
    ax.set_title(f'Top {top_n} 节点的生态系数演化\n（按节点类型标注）', 
                fontsize=15, fontweight='bold', pad=15)
    
    # 调整图例位置和样式
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9, 
             bbox_to_anchor=(1.02, 1), borderaxespad=0)
    
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 添加水平参考线（均值）
    mean_E = np.mean(last_E)
    ax.axhline(y=mean_E, color='red', linestyle=':', linewidth=1, alpha=0.5, 
              label=f'平均值: {mean_E:.6f}')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  已保存演化曲线: {save_path}")
    else:
        plt.show()


# ============================================================================
# PageRank可视化函数
# ============================================================================

def visualize_network_with_pagerank_top5(G, pgr_values, node_type_dict, node_to_idx, all_nodes,
                                         period_idx, save_path):
    """
    可视化网络结构并标记PageRank Top 5节点
    
    参数:
        G: NetworkX图
        pgr_values: PageRank值字典
        node_type_dict: 节点类型字典
        node_to_idx: 节点到索引的映射
        all_nodes: 所有节点列表
        period_idx: 当前期数
        save_path: 保存路径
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
    pos = create_layered_layout(G, node_type_dict, node_to_idx, all_nodes)
    
    # 找出PageRank Top 5节点
    pgr_with_nodes = [(node, pgr_values.get(node, 0.0)) for node in G.nodes()]
    pgr_with_nodes.sort(key=lambda x: x[1], reverse=True)
    top5_nodes = set([node for node, _ in pgr_with_nodes[:5]])
    
    # 准备节点颜色和大小
    node_colors = []
    node_sizes = []
    node_labels = {}
    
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
        
        # 如果是Top 5节点，使用金色
        if node in top5_nodes:
            rank = [n for n, _ in pgr_with_nodes].index(node)
            node_colors.append(TOP_NODE_COLORS[rank])
            node_sizes.append(1200)
            # 添加标签
            pgr_val = pgr_values.get(node, 0.0)
            node_labels[node] = f"#{rank+1}\n{pgr_val:.4f}"
        else:
            node_colors.append(TYPE_COLORS[node_type])
            node_sizes.append(300)
    
    # 绘制边
    nx.draw_networkx_edges(G, pos, alpha=0.2, width=0.5, 
                          edge_color='gray', arrows=True, 
                          arrowsize=10, ax=ax)
    
    # 绘制节点
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                          node_size=node_sizes, alpha=0.8, ax=ax)
    
    # 绘制Top 5节点的标签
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
        legend_elements.append(mpatches.Patch(color=TYPE_COLORS[type_idx], 
                                             label=f'{label}'))
    
    # Top 5图例
    legend_elements.append(mpatches.Patch(color='white', label=''))
    for i in range(5):
        legend_elements.append(mpatches.Patch(color=TOP_NODE_COLORS[i], 
                                             label=f'Top {i+1}'))
    
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    # 设置标题
    num_edges = len(G.edges())
    top5_info = ', '.join([f"#{i+1}:{pgr_values.get(n, 0):.4f}" 
                          for i, (n, _) in enumerate(pgr_with_nodes[:5])])
    
    ax.set_title(f'第 {period_idx} 期动态网络结构与PageRank Top 5\n' + 
                f'节点数: {num_nodes}, 边数: {num_edges}\n' +
                f'Top 5 PageRank: {top5_info}',
                fontsize=14, fontweight='bold', pad=20)
    
    ax.axis('off')
    
    # 保存图片
    plt.savefig(save_path, dpi=120, bbox_inches='tight', pad_inches=0.5)
    plt.close()
    
    print(f"  已保存PageRank图: {save_path}")


def plot_pagerank_evolution(pgr_values_all_periods, node_to_idx, all_nodes, node_type_dict,
                            top_n=10, save_path=None):
    """
    绘制Top N节点的PageRank演化曲线
    
    参数:
        pgr_values_all_periods: 所有期的PageRank值列表
        node_to_idx: 节点到索引的映射
        all_nodes: 所有节点列表
        node_type_dict: 节点类型字典
        top_n: 显示前N个节点
        save_path: 保存路径
    """
    # 找出总体Top N节点（按最后一期的PageRank）
    last_pgr = pgr_values_all_periods[-1]
    
    # 将字典转换为列表（关键修复：使用节点名而非索引）
    if isinstance(last_pgr, dict):
        last_pgr_list = []
        for node in all_nodes:
            last_pgr_list.append(last_pgr.get(node, 0.0))
    else:
        last_pgr_list = last_pgr
    
    top_indices = sorted(range(len(last_pgr_list)), key=lambda i: last_pgr_list[i], reverse=True)[:top_n]
    
    # 创建索引到节点名的反向映射
    idx_to_node = {idx: node for node, idx in node_to_idx.items()}
    
    # 提取每个节点的时间序列
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # 为每条线使用不同的颜色和标记
    colors = plt.cm.tab10(np.linspace(0, 1, top_n))
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
    
    for rank, idx in enumerate(top_indices):
        # 获取节点名称
        node_name = idx_to_node.get(idx, f"节点{idx}")
        
        # 提取时间序列（关键修复：使用节点名查询）
        pgr_series = []
        for pgr_vals in pgr_values_all_periods:
            if isinstance(pgr_vals, dict):
                # 字典格式：使用节点名查询
                pgr_series.append(pgr_vals.get(node_name, 0.0))
            else:
                # 列表格式
                pgr_series.append(pgr_vals[idx] if idx < len(pgr_vals) else 0.0)
        
        # 获取节点名称和类型
        node_name = idx_to_node.get(idx, f"节点{idx}")
        node_type = node_type_dict.get(node_name, 0)
        type_label = TYPE_LABELS[node_type]
        
        # 构建图例标签
        final_value = last_pgr_list[idx]
        label = f'#{rank+1} {node_name} ({type_label}) - {final_value:.4f}'
        
        ax.plot(pgr_series, 
               marker=markers[rank % len(markers)], 
               markersize=5, 
               linewidth=2.5, 
               color=colors[rank],
               label=label, 
               alpha=0.85)
    
    ax.set_xlabel('期数', fontsize=13, fontweight='bold')
    ax.set_ylabel('PageRank值', fontsize=13, fontweight='bold')
    ax.set_title(f'Top {top_n} 节点的PageRank演化\n（按节点类型标注）', 
                fontsize=15, fontweight='bold', pad=15)
    
    # 调整图例位置和样式
    ax.legend(loc='upper left', fontsize=9, framealpha=0.9, 
             bbox_to_anchor=(1.02, 1), borderaxespad=0)
    
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 添加水平参考线（均值）
    mean_pgr = np.mean(last_pgr_list)
    ax.axhline(y=mean_pgr, color='red', linestyle=':', linewidth=1, alpha=0.5, 
              label=f'平均值: {mean_pgr:.6f}')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  已保存PageRank演化曲线: {save_path}")
    else:
        plt.show()


def visualize_all_periods_pagerank(G_list, pgr_values_all_periods, node_type_dict,
                                   node_to_idx, all_nodes, output_dir='visualizations_pagerank'):
    """
    为所有期生成PageRank可视化图片
    
    参数:
        G_list: 图列表
        pgr_values_all_periods: 所有期的PageRank值
        node_type_dict: 节点类型字典
        node_to_idx: 节点到索引的映射
        all_nodes: 所有节点列表
        output_dir: 输出目录
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n开始生成 {len(G_list)} 期的PageRank可视化图片...")
    
    for period_idx, G in enumerate(G_list):
        # 使用对应期的PageRank值
        pgr_values = pgr_values_all_periods[period_idx]
        
        # 生成文件名
        save_path = os.path.join(output_dir, f'pagerank_period_{period_idx:02d}.png')
        
        # 生成可视化
        visualize_network_with_pagerank_top5(G, pgr_values, node_type_dict,
                                            node_to_idx, all_nodes,
                                            period_idx, save_path)
        
        # 每10期显示进度
        if (period_idx + 1) % 10 == 0:
            print(f"  已完成 {period_idx + 1}/{len(G_list)} 期")
    
    print(f"\n所有PageRank可视化图片已生成！位置: {output_dir}/")


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    print("可视化模块已加载")
    print("可用函数:")
    print("  - visualize_network_with_top5(): 单期网络可视化")
    print("  - visualize_all_periods(): 批量生成所有期")
    print("  - plot_E_evolution(): 生态系数演化曲线")

