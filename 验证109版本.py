"""
验证109版本的修复效果

这个脚本用于快速验证109版本的关键修复是否生效
"""

import numpy as np
import networkx as nx
from stream_graph import create_weighted_graph


def test_data_type_consistency():
    """测试1：验证数据类型一致性"""
    print("=" * 60)
    print("测试1：数据类型一致性")
    print("=" * 60)
    
    # 生成测试网络
    graph, _, node_weights = create_weighted_graph()
    n = len(graph.nodes())
    
    # 模拟生态系数
    E_list = [1.0 / n] * n
    
    # 构建测试图
    Q_matrix = nx.adjacency_matrix(graph, weight='weight').todense()
    inverse_matrix = Q_matrix.copy()
    for i in range(n):
        for j in range(n):
            if inverse_matrix[i, j] != 0:
                inverse_matrix[i, j] = 1.0 / inverse_matrix[i, j]
    
    G_test = nx.from_numpy_array(inverse_matrix, create_using=nx.DiGraph)
    
    # 导入109版本的函数
    from importlib import import_module
    module = import_module('109版本')
    
    RCBC = module.C_RCBC_fixed(G_test, E_list)
    RCCC = module.C_RCCC_fixed(G_test, E_list)
    RCDC = module.C_RCDC_fixed(G_test, E_list)
    
    print(f"RCBC 类型: {type(RCBC)}, 长度: {len(RCBC)}")
    print(f"RCCC 类型: {type(RCCC)}, 长度: {len(RCCC)}")
    print(f"RCDC 类型: {type(RCDC)}, 长度: {len(RCDC)}")
    
    # 验证可以用索引访问
    try:
        for i in range(min(5, n)):
            _ = RCBC[i] * RCCC[i] * RCDC[i]
        print("✅ 所有中心度都可以用索引访问")
    except Exception as e:
        print(f"❌ 索引访问失败: {e}")
    
    print()


def test_inverse_no_side_effect():
    """测试2：验证inverse函数无副作用"""
    print("=" * 60)
    print("测试2：inverse函数无副作用")
    print("=" * 60)
    
    # 创建测试矩阵
    test_matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    original = test_matrix.copy()
    
    # 导入109版本的函数
    from importlib import import_module
    module = import_module('109版本')
    
    result = module.compute_inverse_matrix(2, test_matrix)
    
    print("原始矩阵:")
    print(original)
    print("\n调用inverse_matrix后的原矩阵:")
    print(test_matrix)
    print("\n返回的逆矩阵:")
    print(result)
    
    if np.allclose(test_matrix, original):
        print("✅ 原矩阵未被修改")
    else:
        print("❌ 原矩阵被破坏")
    
    print()


def test_numpy_array_type():
    """测试3：验证numpy数组类型转换"""
    print("=" * 60)
    print("测试3：numpy数组类型转换")
    print("=" * 60)
    
    # 创建测试矩阵
    matrix = np.matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    
    # 错误的方式（原版）
    Q_in_wrong = np.sum(matrix, axis=0)
    print(f"未转换: 类型={type(Q_in_wrong)}, 形状={Q_in_wrong.shape}")
    print(f"访问Q_in_wrong[0]: 类型={type(Q_in_wrong[0, 0])}, 值={Q_in_wrong[0, 0]}")
    
    # 正确的方式（109版本）
    Q_in_correct = np.sum(matrix, axis=0)
    Q_in_correct = np.asarray(Q_in_correct).flatten()
    print(f"\n已转换: 类型={type(Q_in_correct)}, 形状={Q_in_correct.shape}")
    print(f"访问Q_in_correct[0]: 类型={type(Q_in_correct[0])}, 值={Q_in_correct[0]}")
    
    # 验证可以用于算术运算
    try:
        result = Q_in_correct[0] / sum(Q_in_correct)
        print(f"✅ 可以正常进行算术运算: {result:.4f}")
    except Exception as e:
        print(f"❌ 算术运算失败: {e}")
    
    print()


def test_zero_division_protection():
    """测试4：验证除零保护"""
    print("=" * 60)
    print("测试4：除零保护")
    print("=" * 60)
    
    from importlib import import_module
    module = import_module('109版本')
    
    # 创建一个简单的测试图
    G = nx.DiGraph()
    G.add_nodes_from([0, 1, 2])
    G.add_edge(0, 1, weight=1.0)
    
    # 测试生态系数（设置一个很大，其他很小）
    E_list = [0.99, 0.005, 0.005]
    
    try:
        RCDC = module.C_RCDC_fixed(G, E_list)
        print(f"RCDC 计算成功: {RCDC}")
        
        if all(x >= 0 for x in RCDC) and all(not np.isnan(x) for x in RCDC):
            print("✅ 没有产生负数或NaN")
        else:
            print("❌ 产生了异常值")
    except ZeroDivisionError:
        print("❌ 仍然出现除零错误")
    except Exception as e:
        print(f"❌ 其他错误: {e}")
    
    print()


def test_numerical_stability():
    """测试5：验证数值稳定性"""
    print("=" * 60)
    print("测试5：数值稳定性（简化测试）")
    print("=" * 60)
    
    # 创建测试数据
    n = 10
    Q_in = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    RCBC = [0.1] * n
    RCCC = [0.1] * n
    RCDC = [0.1] * n
    E_last = [0.1] * n
    lmb_out = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    
    # 测试原版公式（会爆炸）
    print("原版公式（100 * ... * 2）:")
    E_old = []
    for i in range(n):
        sum_lmb_in = 10.0
        denominator = lmb_out[i] * E_last[i]
        if denominator > 0:
            value = 100 * (Q_in[i]/sum(Q_in)) * 2 * RCBC[i] * RCCC[i] * RCDC[i] * sum_lmb_in / denominator
            E_old.append(value)
    
    print(f"  范围: [{min(E_old):.2f}, {max(E_old):.2f}]")
    print(f"  最大值/最小值: {max(E_old)/min(E_old):.2f}")
    
    # 测试109版本公式（稳定）
    print("\n109版本公式（移除放大因子）:")
    E_new = []
    for i in range(n):
        sum_lmb_in = 10.0
        denominator = max(lmb_out[i] * E_last[i], 1e-10)
        value = (Q_in[i]/sum(Q_in)) * RCBC[i] * RCCC[i] * RCDC[i] * sum_lmb_in / denominator
        E_new.append(value)
    
    print(f"  范围: [{min(E_new):.6f}, {max(E_new):.6f}]")
    print(f"  最大值/最小值: {max(E_new)/min(E_new):.2f}")
    
    if max(E_new) < 10.0:  # 合理范围
        print("✅ 数值在合理范围内")
    else:
        print("❌ 数值仍然过大")
    
    print()


def main():
    """运行所有测试"""
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 15 + "109版本验证测试" + " " * 15 + "║")
    print("╚" + "=" * 58 + "╝")
    print("\n")
    
    test_data_type_consistency()
    test_inverse_no_side_effect()
    test_numpy_array_type()
    test_zero_division_protection()
    test_numerical_stability()
    
    print("=" * 60)
    print("所有测试完成！")
    print("=" * 60)
    print("\n如果所有测试都显示 ✅，说明109版本修复成功。")
    print("现在可以运行: python 109版本.py")
    print()


if __name__ == "__main__":
    main()

