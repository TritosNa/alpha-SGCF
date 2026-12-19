import matplotlib.pyplot as plt
import numpy as np

# 数据（单位秒）
data = {
    "PIP":     [13, 463, 544, 4],
    "NHSM":    [14, 479, 620, 4],
    "BCF":     [107, 3660, 1926, 162],
    "NHSMKL":  [255, 4877, 2474, 495],
    "RJaccard":[13, 462, 628, 4],
    "RJMSD":   [13, 446, 604, 4],
    "MPIP":    [13, 466, 548, 4],
    "EGJSM":   [16, 648, 706, 6],
    "EPIP":    [13, 462, 554, 4],
    "WCF":     [390, 7340, 3547, 773],
    "α_SGCF":  [184, 7502, 4173, 261]
}

datasets = ["Movielens-100K", "Movielens-1M", "Yahoo Music", "Filmtrust"]

# 转换成小时
methods = list(data.keys())
values = np.array(list(data.values())) / 60  # 秒 -> 小时

# 定义颜色和填充样式（循环使用）
colors = [
    "sienna", "greenyellow", "b", "rosybrown", "g", 
    "c", "m", "y", "k", "tab:orange", "r"
]
hatches = ["/", "\\", "|", "-", "+", "x", "o", "O", ".", "*", ""]

# 绘图
fig, axes = plt.subplots(1, len(datasets), figsize=(16, 4), sharey=True)

x = np.arange(len(methods))

for i, ax in enumerate(axes):
    for j, method in enumerate(methods):
        ax.bar(
            j, values[j, i],
            color=colors[j % len(colors)],
            hatch=hatches[j % len(hatches)],
            edgecolor="black",
            label=method if i == 0 else ""  # 只在第一个子图添加图例
        )
    # ax.set_xticks(x)
    # ax.set_xticklabels(methods, rotation=90, fontsize=8)
    ax.set_title(datasets[i])
    ax.set_xlabel("Methods")
    ax.set_ylabel("Time consumption (minutes)")

# 加图例（避免重复，用第一个子图的label）
fig.legend(methods, loc="lower center", ncol=11)
plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig(f'./Pictures/time_consume.png', dpi=300, bbox_inches='tight', pad_inches=0.1)
plt.show()
