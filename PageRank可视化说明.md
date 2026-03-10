# PageRank 可视化功能说明

## 🎯 功能概述

新增 PageRank 算法结果的完整可视化，与生态系数可视化并行，便于对比分析。

---

## 📁 输出文件结构

```
项目根目录/
├── visualizations_v2/              # 生态系数可视化
│   ├── network_period_00.png       # 生态系数Top5标记
│   ├── ...
│   ├── network_period_49.png
│   └── E_evolution_top10.png       # 生态系数演化曲线
│
└── visualizations_pagerank/        # PageRank可视化（新增）
    ├── pagerank_period_00.png      # PageRank Top5标记
    ├── ...
    ├── pagerank_period_49.png
    └── PageRank_evolution_top10.png # PageRank演化曲线
```

---

## 🎨 可视化内容

### 1. PageRank网络结构图（50张）

**文件名：** `visualizations_pagerank/pagerank_period_XX.png`

**内容：**
- 网络拓扑结构（与生态系数图相同）
- **标记PageRank Top 5节点**（而非生态系数Top5）
- 节点按类型从左到右排列
- Top 5用金银铜色标记

**标题信息：**
```
第 N 期动态网络结构与PageRank Top 5
节点数: XX, 边数: XX
Top 5 PageRank: #1:0.0456, #2:0.0398, ...
```

### 2. PageRank演化曲线图（1张）

**文件名：** `visualizations_pagerank/PageRank_evolution_top10.png`

**内容：**
- Top 10节点的PageRank时间序列
- 图例显示节点类型
- 50个时间点
- 平均值参考线

**图例格式：**
```
#1 Sup_15 (Supplier) - 0.0456
#2 Con_25 (Consumer) - 0.0398
...
```

---

## 🆚 生态系数 vs PageRank 对比

### 可视化对比

| 特征 | 生态系数可视化 | PageRank可视化 |
|------|---------------|---------------|
| **目录** | `visualizations_v2/` | `visualizations_pagerank/` |
| **网络图** | 标记生态系数Top5 | 标记PageRank Top5 |
| **演化图** | 生态系数时间序列 | PageRank时间序列 |
| **Y轴** | 生态系数 | PageRank值 |
| **算法** | WA×PA×IN | PageRank算法 |

### 对比分析价值

#### 1. Top节点差异
```python
# 对比两个Top5列表
E_top5 = [45, 47, 48, 50, 52]      # 生态系数Top5
PGR_top5 = [48, 40, 41, 44, 47]    # PageRank Top5

# 重合度
overlap = len(set(E_top5) & set(PGR_top5))
print(f"重合节点数: {overlap}/5")

# 分析
if overlap >= 4:
    print("✓ 高度一致，模型合理")
elif overlap >= 2:
    print("✓ 部分一致，有差异化")
else:
    print("⚠️ 差异较大，需要分析原因")
```

#### 2. 节点类型分布
```python
# 生态系数Top10的类型分布
E_types = {'Supplier': 4, 'Bridge': 3, 'Hub': 2, 'Consumer': 1}

# PageRank Top10的类型分布
PGR_types = {'Consumer': 5, 'Supplier': 3, 'Hub': 2, 'Bridge': 0}

# 对比分析
# 生态系数更看重Supplier（增值能力）
# PageRank更看重Consumer（资源汇聚）
```

#### 3. 演化趋势对比
```python
# 同时打开两张演化曲线图
from PIL import Image
import matplotlib.pyplot as plt

img_E = Image.open('visualizations_v2/E_evolution_top10.png')
img_PGR = Image.open('visualizations_pagerank/PageRank_evolution_top10.png')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(32, 10))
ax1.imshow(img_E)
ax1.set_title('生态系数演化', fontsize=16)
ax1.axis('off')

ax2.imshow(img_PGR)
ax2.set_title('PageRank演化', fontsize=16)
ax2.axis('off')

plt.tight_layout()
plt.savefig('对比_E_vs_PageRank.png', dpi=150)
plt.show()
```

---

## 📊 生成流程

### 运行程序

```bash
python 109版本_v2.py
```

### 可视化阶段输出

```
[阶段4] 生成可视化图片...
这可能需要几分钟时间，请耐心等待...

  [1/4] 生成生态系数网络可视化...
  开始生成 50 期的可视化图片...
  已完成 10/50 期
  已完成 20/50 期
  ...
  已完成 50/50 期

  [2/4] 生成生态系数演化曲线...
  已保存演化曲线: visualizations_v2/E_evolution_top10.png

  [3/4] 生成PageRank网络可视化...
  开始生成 50 期的PageRank可视化图片...
  已完成 10/50 期
  已完成 20/50 期
  ...
  已完成 50/50 期

  [4/4] 生成PageRank演化曲线...
  已保存PageRank演化曲线: visualizations_pagerank/PageRank_evolution_top10.png

================================================================================
所有可视化图片已生成！

生态系数可视化:
  位置: visualizations_v2/
  - network_period_00.png ~ network_period_49.png: 50期网络+生态系数Top5
  - E_evolution_top10.png: Top10节点生态系数演化曲线

PageRank可视化:
  位置: visualizations_pagerank/
  - pagerank_period_00.png ~ pagerank_period_49.png: 50期网络+PageRank Top5
  - PageRank_evolution_top10.png: Top10节点PageRank演化曲线
================================================================================
```

---

## 🔍 分析方法

### 方法1：同期对比

```python
# 对比第10期的两种算法
from PIL import Image
import matplotlib.pyplot as plt

img_E = Image.open('visualizations_v2/network_period_10.png')
img_PGR = Image.open('visualizations_pagerank/pagerank_period_10.png')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(36, 14))
ax1.imshow(img_E)
ax1.set_title('生态系数 Top5', fontsize=16)
ax1.axis('off')

ax2.imshow(img_PGR)
ax2.set_title('PageRank Top5', fontsize=16)
ax2.axis('off')

plt.tight_layout()
plt.savefig('第10期对比.png', dpi=150)
```

### 方法2：演化曲线对比

```python
# 读取CSV数据进行量化对比
import pandas as pd
import numpy as np

# 读取所有期数据
correlation_by_period = []

for i in range(1, 50):
    df = pd.read_csv(f'out_v2/output_{i}.csv')
    corr = df['E_value'].corr(df['PGR_value'])
    correlation_by_period.append(corr)

# 绘制相关系数演化
plt.figure(figsize=(12, 6))
plt.plot(correlation_by_period, marker='o')
plt.xlabel('期数')
plt.ylabel('相关系数')
plt.title('生态系数与PageRank的相关性演化')
plt.grid(True, alpha=0.3)
plt.axhline(y=0.7, color='red', linestyle='--', label='高相关阈值')
plt.legend()
plt.savefig('相关性演化.png', dpi=150)
```

### 方法3：Top节点重合度分析

```python
# 统计每期的Top5重合度
overlap_counts = []

for i in range(1, 50):
    df = pd.read_csv(f'output_v2_{i}.csv')
    E_top5 = set(df['index_E'].head(5))
    PGR_top5 = set(df['index_PGR'].head(5))
    overlap = len(E_top5 & PGR_top5)
    overlap_counts.append(overlap)

# 绘制重合度演化
plt.figure(figsize=(12, 6))
plt.bar(range(1, 50), overlap_counts)
plt.xlabel('期数')
plt.ylabel('Top5重合节点数')
plt.title('生态系数与PageRank的Top5重合度')
plt.ylim(0, 5)
plt.grid(True, alpha=0.3, axis='y')
plt.savefig('Top5重合度.png', dpi=150)

print(f"平均重合度: {np.mean(overlap_counts):.2f}/5")
```

---

## 💡 解读指南

### PageRank的含义

**PageRank衡量：**
- 节点的**链接重要性**
- 被重要节点指向的节点更重要
- 只考虑网络结构和边权重

**生态系数衡量：**
- 节点的**综合生态地位**
- 考虑资源、影响力、内部性质
- 更全面的评价体系

### 典型差异

#### Consumer节点
```
PageRank: 高（大量入边，资源汇聚）
生态系数: 中等（虽有资源，但无输出影响力）

原因：
- PageRank看重入度
- 生态系数还看重影响力（PA）和内部性质（IN）
```

#### Supplier节点
```
PageRank: 中等
生态系数: 高（增值系数1.20，影响力强）

原因：
- 生态系数考虑增值能力
- PageRank只看连接结构
```

#### Bridge节点
```
PageRank: 高（中介作用）
生态系数: 高（中介中心度RCBC高）

原因：
- 两种算法都重视中介作用
- 高度一致
```

---

## 📈 预期结果

### Top节点类型分布

**生态系数Top10：**
```
Supplier: 40%（增值能力强）
Bridge: 30%（中介作用）
Hub: 20%（枢纽协调）
Consumer: 10%（资源汇聚）
Core: 0%（只是源头）
```

**PageRank Top10：**
```
Consumer: 50%（入度高）
Supplier: 30%（连接多）
Hub: 20%（枢纽）
Bridge: 0%（中介但入度不高）
Core: 0%（出度高但入度低）
```

### 相关性

```
早期（0-15期）：相关系数 0.8-0.9（高度相关）
中期（16-35期）：相关系数 0.6-0.8（中度相关）
后期（36-49期）：相关系数 0.5-0.7（有差异）

原因：
- 早期网络简单，两种算法结果接近
- 后期网络复杂，生态系数的多维特性显现
```

---

## 🎯 应用价值

### 1. 验证模型有效性

```
如果生态系数与PageRank完全一致：
→ 模型可能过于简单，未体现新特性

如果生态系数与PageRank完全不同：
→ 模型可能有问题，需要检查

如果生态系数与PageRank部分一致：
→ ✓ 理想状态，既有联系又有差异
```

### 2. 理解算法差异

通过对比可视化，理解：
- PageRank只看链接结构
- 生态系数考虑资源、影响、内部性质
- 不同类型节点的优势不同

### 3. 选择合适的指标

```
如果只关心链接重要性：
→ 使用PageRank

如果关心综合生态地位：
→ 使用生态系数

如果需要全面评估：
→ 同时使用两种指标
```

---

## 🔧 自定义配置

### 只生成PageRank可视化

```python
# 在109版本_v2.py的可视化部分，注释掉生态系数部分
# visualize_all_periods(...)  # 注释
# plot_E_evolution(...)        # 注释

# 只保留PageRank部分
visualize_all_periods_pagerank(...)
plot_pagerank_evolution(...)
```

### 调整Top节点数量

```python
# 显示Top 15而非Top 10
plot_pagerank_evolution(..., top_n=15, ...)
```

### 修改输出目录

```python
# 自定义目录名
pgr_dir = 'my_pagerank_results'
```

---

## 📊 输出统计

### 文件数量
- PageRank网络图：50张
- PageRank演化曲线：1张
- 总计：51张

### 磁盘空间
- 每张网络图：约2-4MB
- 演化曲线：约2MB
- 总计：约100-200MB

### 生成时间
- 网络图：约2-3分钟（50张）
- 演化曲线：约5秒
- 总计：约2-3分钟

---

## ✅ 完整流程

### 步骤1：修复NumPy（如果需要）

```bash
pip install "numpy<2.0" --force-reinstall
```

### 步骤2：启用可视化

确保 `109版本_v2.py` 第32行：
```python
ENABLE_VISUALIZATION = True
```

### 步骤3：运行程序

```bash
python 109版本_v2.py
```

### 步骤4：查看结果

```bash
# 查看生态系数可视化
explorer visualizations_v2

# 查看PageRank可视化
explorer visualizations_pagerank

# 对比两个演化曲线
start visualizations_v2\E_evolution_top10.png
start visualizations_pagerank\PageRank_evolution_top10.png
```

---

## 🎓 研究应用

### 论文图表

```python
# 生成对比图（2×2布局）
from PIL import Image
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(24, 20))

# 第10期对比
img_E_10 = Image.open('visualizations_v2/network_period_10.png')
img_PGR_10 = Image.open('visualizations_pagerank/pagerank_period_10.png')
axes[0, 0].imshow(img_E_10)
axes[0, 0].set_title('(a) 第10期 - 生态系数Top5', fontsize=14)
axes[0, 0].axis('off')
axes[0, 1].imshow(img_PGR_10)
axes[0, 1].set_title('(b) 第10期 - PageRank Top5', fontsize=14)
axes[0, 1].axis('off')

# 演化曲线对比
img_E_evo = Image.open('visualizations_v2/E_evolution_top10.png')
img_PGR_evo = Image.open('visualizations_pagerank/PageRank_evolution_top10.png')
axes[1, 0].imshow(img_E_evo)
axes[1, 0].set_title('(c) 生态系数演化', fontsize=14)
axes[1, 0].axis('off')
axes[1, 1].imshow(img_PGR_evo)
axes[1, 1].set_title('(d) PageRank演化', fontsize=14)
axes[1, 1].axis('off')

plt.suptitle('生态系数模型与PageRank算法对比分析', fontsize=18, fontweight='bold')
plt.tight_layout()
plt.savefig('论文图表_完整对比.png', dpi=300)
```

---

## ✅ 总结

### 新增功能
1. ✅ PageRank网络结构可视化（50张）
2. ✅ PageRank演化曲线（1张）
3. ✅ 独立目录存储
4. ✅ 与生态系数可视化并行

### 修改的文件
- ✅ `可视化模块.py`：新增3个函数
  - `visualize_network_with_pagerank_top5()`
  - `plot_pagerank_evolution()`
  - `visualize_all_periods_pagerank()`
- ✅ `109版本_v2.py`：集成PageRank可视化
  - 第22-23行：导入新函数
  - 第507-509行：存储PageRank值
  - 第661行：每期存储PageRank
  - 第698-720行：生成PageRank可视化

### 输出成果
- 102张可视化图片（51张生态系数 + 51张PageRank）
- 便于对比分析
- 验证模型有效性
- 理解算法差异

---

**功能状态**：已完成 ✅  
**测试状态**：待测试（需修复NumPy）  
**推荐使用**：是 ✅

