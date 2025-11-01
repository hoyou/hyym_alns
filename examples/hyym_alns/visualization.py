import matplotlib
import matplotlib.pyplot as plt
import numpy as np


def plot_solution(solution, data, name="CVRP solution", save_path=None, show=False):
    """绘制解的路径图"""
    fig, ax = plt.subplots(figsize=(12, 10))
    cmap = matplotlib.cm.rainbow(np.linspace(0, 1, len(solution.routes)))

    # 绘制每条路径
    for idx, route in enumerate(solution.routes):
        x_coords = [data["node_coord"][loc][0] for loc in [0] + route + [0]]
        y_coords = [data["node_coord"][loc][1] for loc in [0] + route + [0]]
        ax.plot(x_coords, y_coords, color=cmap[idx], marker=".", label=f"Route {idx + 1}")

    # 绘制所有客户点
    customer_coords = [data["node_coord"][i] for i in range(1, data["dimension"])]
    if customer_coords:
        customer_x = [coord[0] for coord in customer_coords]
        customer_y = [coord[1] for coord in customer_coords]
        ax.scatter(customer_x, customer_y, c='lightblue', s=50, zorder=1, alpha=0.6)

    # 标记depot
    depot_coord = data["node_coord"][0]
    ax.scatter(depot_coord[0], depot_coord[1],
               c="red", marker="*", s=750,
               zorder=3, label="Depot",
               edgecolors='darkred', linewidths=2)

    ax.set_title(f"{name}\nTotal distance: {solution.objective():.2f}")
    ax.set_xlabel("X-coordinate")
    ax.set_ylabel("Y-coordinate")
    ax.legend(frameon=True, ncol=3, loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  图片已保存: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_clustering(data, cluster_info, save_path=None, show=False):
    """
    绘制聚类结果图

    参数:
        data: 问题数据
        cluster_info: 聚类信息字典
            {
                'stage1': {cluster_id: [customer_ids]},
                'stage2': {(stage1_id, stage2_id): [customer_ids]}
            }
        save_path: 保存路径
        show: 是否显示图片
    """
    if cluster_info is None:
        print("  无聚类信息，跳过聚类可视化")
        return

    # 创建子图: 一阶段聚类 + 二阶段聚类
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))

    # ========== 绘制一阶段聚类 ==========
    stage1_clusters = cluster_info['stage1']
    n_stage1 = len(stage1_clusters)

    # 使用不同的颜色表示不同的簇
    colors1 = plt.cm.tab10(np.linspace(0, 1, n_stage1))

    for idx, (cluster_id, customers) in enumerate(stage1_clusters.items()):
        coords = [data["node_coord"][c] for c in customers]
        x = [coord[0] for coord in coords]
        y = [coord[1] for coord in coords]
        ax1.scatter(x, y, c=[colors1[idx]], s=100, label=f'Cluster {cluster_id}',
                    alpha=0.7, edgecolors='black', linewidths=1)

    # 标记depot
    depot_coord = data["node_coord"][0]
    ax1.scatter(depot_coord[0], depot_coord[1],
                c="red", marker="*", s=1000,
                zorder=3, label="Depot",
                edgecolors='darkred', linewidths=2)

    ax1.set_title(f"Stage 1: K-means++ Clustering\n({n_stage1} clusters)", fontsize=14, fontweight='bold')
    ax1.set_xlabel("X-coordinate", fontsize=12)
    ax1.set_ylabel("Y-coordinate", fontsize=12)
    ax1.legend(frameon=True, loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # ========== 绘制二阶段聚类 ==========
    stage2_clusters = cluster_info['stage2']

    # 为每个一阶段簇分配基础颜色
    stage1_base_colors = plt.cm.tab10(np.linspace(0, 1, n_stage1))

    # 为每个二阶段子簇分配渐变颜色
    for (stage1_id, stage2_id), customers in stage2_clusters.items():
        # 获取一阶段的基础颜色
        base_color = stage1_base_colors[stage1_id]

        # 计算该一阶段簇有多少个二阶段子簇
        n_sub_clusters = sum(1 for (s1, s2) in stage2_clusters.keys() if s1 == stage1_id)

        # 生成渐变色 (从基础色到更深/更浅的变体)
        if n_sub_clusters > 1:
            # 使用亮度变化创建渐变
            brightness = 0.5 + 0.5 * (stage2_id / (n_sub_clusters - 1))
            sub_color = base_color * brightness
            sub_color[3] = 0.7  # alpha
        else:
            sub_color = base_color

        coords = [data["node_coord"][c] for c in customers]
        x = [coord[0] for coord in coords]
        y = [coord[1] for coord in coords]

        ax2.scatter(x, y, c=[sub_color], s=100,
                    label=f'C{stage1_id}.{stage2_id}',
                    alpha=0.7, edgecolors='black', linewidths=1)

    # 标记depot
    ax2.scatter(depot_coord[0], depot_coord[1],
                c="red", marker="*", s=1000,
                zorder=3, label="Depot",
                edgecolors='darkred', linewidths=2)

    ax2.set_title(f"Stage 2: Sub-clustering\n({len(stage2_clusters)} sub-clusters)",
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel("X-coordinate", fontsize=12)
    ax2.set_ylabel("Y-coordinate", fontsize=12)
    ax2.legend(frameon=True, loc='best', fontsize=8, ncol=2)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  聚类图片已保存: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_objectives(result, save_path=None, show=False, figsize=(12, 6)):
    """绘制目标函数迭代曲线"""
    fig, ax = plt.subplots(figsize=figsize)
    result.plot_objectives(ax=ax)
    ax.set_title("Objective function over iterations")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective Value")
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  图片已保存: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()