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
        ax.plot(x_coords, y_coords, color=cmap[idx], marker=".")

    # 标记depot
    depot_kwargs = dict(label="Depot", zorder=3, marker="*", s=750)
    ax.scatter(*data["node_coord"][0], c="tab:red", **depot_kwargs)

    ax.set_title(f"{name}\n Total distance: {solution.objective():.2f}")
    ax.set_xlabel("X-coordinate")
    ax.set_ylabel("Y-coordinate")
    ax.legend(frameon=False, ncol=3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  图片已保存: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_objectives(result, save_path=None, show=False, figsize=(12, 6)):
    """绘制目标函数迭代曲线"""
    fig, ax = plt.subplots(figsize=figsize)
    result.plot_objectives(ax=ax)
    ax.set_title("Objective function over iterations")

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  图片已保存: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()