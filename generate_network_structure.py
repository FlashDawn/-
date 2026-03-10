"""
Generate network structure plots for specific periods
Show dynamic network construction results without ecological coefficients and PageRank values
"""

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import os
from stream_graph import create_weighted_graph

# Node type colors and labels
TYPE_COLORS = ['red', 'teal', 'blue', 'orange', 'lightgreen']
TYPE_LABELS = ['Core', 'Hub', 'Bridge', 'Supplier', 'Consumer']

def create_layered_layout(G):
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
    Visualize network structure (pure structure, no values)
    """
    # Adjust figure size based on node count
    num_nodes = len(G.nodes())
    
    if num_nodes <= 30:
        fig_height = 10
    elif num_nodes <= 60:
        fig_height = 12
    else:
        fig_height = 14
    
    fig, ax = plt.subplots(figsize=(18, fig_height))
    
    # Create layered layout
    pos = create_layered_layout(G)
    
    # Prepare node colors and sizes
    node_colors = []
    node_sizes = []
    
    for node in G.nodes():
        # Determine node type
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
        node_sizes.append(400)  # Uniform size
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.8, 
                          edge_color='gray', arrows=True, 
                          arrowsize=15, ax=ax)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                          node_size=node_sizes, alpha=0.8, ax=ax)
    
    # Draw node labels (only node names, no values)
    node_labels = {node: node for node in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=node_labels, 
                           font_size=8, font_weight='bold', ax=ax)
    
    # Set axis limits
    ax.set_xlim(-1, 13)
    ax.set_ylim(-5, 5)
    
    # Add type separators and labels
    for i in range(5):
        x = i * 3.0
        ax.axvline(x=x, color='lightgray', linestyle='--', linewidth=1, alpha=0.5)
        ax.text(x, 4.5, TYPE_LABELS[i], fontsize=12, fontweight='bold',
               ha='center', va='bottom')
    
    # Add legend
    legend_elements = []
    
    # Type legend
    for type_idx, label in enumerate(TYPE_LABELS):
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                        markerfacecolor=TYPE_COLORS[type_idx], 
                                        markersize=10, label=label))
    
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10, 
             framealpha=0.9, bbox_to_anchor=(1.15, 1))
    
    # Set title
    title = f"Period {period_idx} Network Structure"
    if phase_info:
        title += f" ({phase_info})"
    
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # Add statistics
    stats_text = f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}"
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Save figure
    os.makedirs("network_structure_plots", exist_ok=True)
    save_path = f"network_structure_plots/network_structure_period_{period_idx:02d}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved network structure plot: {save_path}")
    return save_path

def main():
    """Main function"""
    print("=" * 80)
    print("Generate network structure plots for specific periods")
    print("=" * 80)
    
    # Reset dynamic network generator
    import stream_graph
    stream_graph._generator = None
    stream_graph._network_sequence = None
    stream_graph._current_index = 0
    
    # Generate 50 networks
    print("\nGenerating 50 networks...")
    networks = []
    for i in range(50):
        G, layers, weights = create_weighted_graph()
        networks.append(G)
        if (i + 1) % 10 == 0:
            print(f"  Generated {i + 1}/50 networks")
    
    # Determine target periods
    target_periods = [0, 14, 34, 49]
    
    # Determine phase information for each period
    phase_info = {
        0: "Incubation Start",
        14: "Incubation End", 
        34: "Growth End",
        49: "Maturity End"
    }
    
    print(f"\nGenerating network structure plots for specific periods...")
    
    for period_idx in target_periods:
        if period_idx < len(networks):
            G = networks[period_idx]
            info = phase_info.get(period_idx, "")
            save_path = visualize_network_structure(G, period_idx, info)
            
            # Output statistics
            print(f"Period {period_idx}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        else:
            print(f"Warning: Period {period_idx} does not exist")
    
    print("\n" + "=" * 80)
    print("All network structure plots generated!")
    print("Save location: network_structure_plots/")
    print("=" * 80)

if __name__ == "__main__":
    main()
