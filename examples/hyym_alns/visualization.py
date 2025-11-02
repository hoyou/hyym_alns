import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull


# ==================== 辅助函数 ====================

def _get_stage2_color_maps(n_clusters):
    """获取每个stage1集群的颜色映射"""
    stage2_color_maps = {}
    colormaps = [plt.cm.Blues, plt.cm.Greens, plt.cm.Oranges]
    for stage1_id in range(n_clusters):
        stage2_color_maps[stage1_id] = colormaps[stage1_id % 3]
    return stage2_color_maps


def _build_stage2_maps(stage2_routes, stage1_centers, data, cluster_info):
    """构建stage2相关的映射关系"""
    route_to_cluster = {}
    customer_to_stage2_id = {}
    stage2_counts = {}

    # 构建 route -> stage1_id 映射
    for route_idx, route in enumerate(stage2_routes):
        if route:
            first_customer_coord = data["node_coord"][route[0]]
            min_dist = float('inf')
            nearest_cluster = 0
            for c_id, c_center in stage1_centers.items():
                dist = np.sqrt((first_customer_coord[0] - c_center[0]) ** 2 +
                               (first_customer_coord[1] - c_center[1]) ** 2)
                if dist < min_dist:
                    min_dist = dist
                    nearest_cluster = c_id
            route_to_cluster[route_idx] = nearest_cluster

    # 构建 customer -> stage2_id 映射和stage2计数
    if cluster_info and 'stage2' in cluster_info:
        for (s1_id, s2_id), customers in cluster_info['stage2'].items():
            for c in customers:
                customer_to_stage2_id[c] = s2_id
            if s1_id not in stage2_counts:
                stage2_counts[s1_id] = 0
            stage2_counts[s1_id] += 1

    return route_to_cluster, customer_to_stage2_id, stage2_counts


def _get_stage2_color(stage1_id, stage2_id, stage2_counts, stage2_color_maps, n_clusters):
    """获取stage2子集群的颜色"""
    n_stage2 = stage2_counts.get(stage1_id, 1)
    color_idx = stage2_id % max(n_stage2, 1)
    colormap = stage2_color_maps[stage1_id % n_clusters]
    return colormap(0.4 + (color_idx / max(n_stage2, 1)) * 0.5)


def _draw_dbscan_regions(ax, cluster_info, data, stage1_centers, stage2_counts,
                         stage2_color_maps, n_clusters):
    """绘制DBSCAN集群区域"""
    if not cluster_info or 'stage2' not in cluster_info:
        return

    for (stage1_id, stage2_id), customers in cluster_info['stage2'].items():
        if not customers or stage2_id < 0:  # 跳过噪声点
            continue

        if len(customers) < 3:  # 需要至少3个点来形成多边形
            continue

        cluster_coords = np.array([data["node_coord"][c] for c in customers])
        cluster_color = _get_stage2_color(stage1_id, stage2_id, stage2_counts,
                                          stage2_color_maps, n_clusters)

        try:
            hull = ConvexHull(cluster_coords)
            hull_points = cluster_coords[hull.vertices]
            polygon = Polygon(hull_points, alpha=0.12, facecolor=cluster_color,
                              edgecolor=cluster_color, linewidth=1.5, linestyle='-', zorder=0)
            ax.add_patch(polygon)
        except Exception:
            # 凸包失败时，使用圆形区域
            center = np.mean(cluster_coords, axis=0)
            distances = np.linalg.norm(cluster_coords - center, axis=1)
            radius = np.max(distances) * 1.15
            circle = plt.Circle(tuple(center), radius, color=cluster_color, fill=True,
                                linewidth=1.5, alpha=0.12, zorder=0, edgecolor=cluster_color,
                                linestyle='-')
            ax.add_patch(circle)


def _draw_stage2_routes(ax, stage2_routes, stage1_centers, data, route_to_cluster,
                        customer_to_stage2_id, stage2_counts, stage2_color_maps, n_clusters):
    """绘制Stage 2路线"""
    for route_idx, route in enumerate(stage2_routes):
        if not route:
            continue

        stage1_id = route_to_cluster.get(route_idx, 0)
        stage1_center = stage1_centers[stage1_id]
        stage2_id = customer_to_stage2_id.get(route[0], 0) if route else 0

        route_color = _get_stage2_color(stage1_id, stage2_id, stage2_counts,
                                        stage2_color_maps, n_clusters)

        x_coords = [stage1_center[0]]
        y_coords = [stage1_center[1]]

        for customer_id in route:
            customer_coord = data["node_coord"][customer_id]
            x_coords.append(customer_coord[0])
            y_coords.append(customer_coord[1])

        x_coords.append(stage1_center[0])
        y_coords.append(stage1_center[1])

        ax.plot(x_coords, y_coords, color=route_color, linewidth=1.2,
                alpha=0.6, zorder=2)

        customer_x = [data["node_coord"][cid][0] for cid in route]
        customer_y = [data["node_coord"][cid][1] for cid in route]
        ax.scatter(customer_x, customer_y, c=[route_color], s=45, alpha=0.7,
                   edgecolors='black', linewidths=0.3, zorder=2.5)


def _add_demand_labels(ax, cluster_info, data, stage2_counts, stage2_color_maps, n_clusters):
    """添加需求量标签"""
    if not cluster_info or 'stage2' not in cluster_info:
        return

    for (stage1_id, stage2_id), customers in cluster_info['stage2'].items():
        if not customers or stage2_id < 0:
            continue

        coords = np.array([data["node_coord"][c] for c in customers])
        cluster_center = np.mean(coords, axis=0)
        total_demand = sum(data["demand"][c] for c in customers)

        ax.text(cluster_center[0], cluster_center[1], f'{int(total_demand)}',
                ha='center', va='center', fontsize=9, fontweight='bold',
                zorder=4.5, bbox=dict(boxstyle='round,pad=0.3',
                                      facecolor='white', alpha=0.5))


def _calculate_stage1_route(depot_coord, stage1_centers):
    """计算Stage 1的最优访问顺序"""
    unvisited = set(stage1_centers.keys())
    route_sequence = []
    current_coord = depot_coord
    total_distance = 0
    path_coords = [depot_coord]

    while unvisited:
        best_center = None
        best_distance = float('inf')

        for center_id in unvisited:
            center_coord = stage1_centers[center_id]
            distance = np.sqrt((center_coord[0] - current_coord[0]) ** 2 +
                               (center_coord[1] - current_coord[1]) ** 2)
            if distance < best_distance:
                best_distance = distance
                best_center = center_id

        if best_center is None:
            break

        route_sequence.append(best_center)
        total_distance += best_distance
        current_coord = stage1_centers[best_center]
        path_coords.append(stage1_centers[best_center])
        unvisited.remove(best_center)

    # 返回仓库
    return_distance = np.sqrt((depot_coord[0] - current_coord[0]) ** 2 +
                              (depot_coord[1] - current_coord[1]) ** 2)
    total_distance += return_distance
    path_coords.append(depot_coord)

    return route_sequence, path_coords, total_distance


def plot_solution(solution, data, name="CVRP solution", save_path=None, show=False):
    """Plot solution routes"""
    fig, ax = plt.subplots(figsize=(12, 10))
    cmap = matplotlib.cm.rainbow(np.linspace(0, 1, len(solution.routes)))

    for idx, route in enumerate(solution.routes):
        x_coords = [data["node_coord"][loc][0] for loc in [0] + route + [0]]
        y_coords = [data["node_coord"][loc][1] for loc in [0] + route + [0]]
        ax.plot(x_coords, y_coords, color=cmap[idx], marker=".", label=f"Route {idx + 1}")

    customer_coords = [data["node_coord"][i] for i in range(1, data["dimension"])]
    if customer_coords:
        customer_x = [coord[0] for coord in customer_coords]
        customer_y = [coord[1] for coord in customer_coords]
        ax.scatter(customer_x, customer_y, c='lightblue', s=50, zorder=1, alpha=0.6)

    depot_coord = data["node_coord"][0]
    ax.scatter(depot_coord[0], depot_coord[1],
               c="red", marker="*", s=750,
               zorder=3, label="Depot",
               edgecolors='darkred', linewidths=2)

    ax.set_title(f"{name}\nTotal cost: {solution.objective():.2f}")
    ax.set_xlabel("X-coordinate")
    ax.set_ylabel("Y-coordinate")
    ax.legend(frameon=True, ncol=3, loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_stage1_dijkstra(stage1_centers, data, save_path=None, show=False):
    """Plot Stage 1 path planning - Single route visiting all cluster centers"""
    fig, ax = plt.subplots(figsize=(14, 10))

    depot_coord = data["node_coord"][0]

    route_sequence, path_coords, total_distance = _calculate_stage1_route(depot_coord, stage1_centers)

    path_x = [coord[0] for coord in path_coords]
    path_y = [coord[1] for coord in path_coords]

    # Plot background customers
    customer_coords = [data["node_coord"][i] for i in range(1, data["dimension"])]
    if customer_coords:
        customer_x = [coord[0] for coord in customer_coords]
        customer_y = [coord[1] for coord in customer_coords]
        ax.scatter(customer_x, customer_y, c='lightgray', s=12, zorder=0, alpha=0.08)

    # Draw main route path
    ax.plot(path_x, path_y, color='#2E86AB', linewidth=3.5, linestyle='-',
            alpha=0.9, marker='o', markersize=9, markerfacecolor='white',
            markeredgecolor='#2E86AB', markeredgewidth=2.5, zorder=3)

    # Add directional arrows
    for i in range(len(path_coords) - 1):
        dx = path_x[i + 1] - path_x[i]
        dy = path_y[i + 1] - path_y[i]
        if dx != 0 or dy != 0:
            ax.arrow(path_x[i] + 0.25 * dx, path_y[i] + 0.25 * dy,
                     0.5 * dx, 0.5 * dy, head_width=2.2, head_length=1.8,
                     fc='#2E86AB', ec='#2E86AB', alpha=0.8, zorder=4, linewidth=2.5)

    # Plot cluster centers
    colors = plt.cm.Set2(np.linspace(0, 1, len(stage1_centers)))
    for idx, (center_id, center_coord) in enumerate(stage1_centers.items()):
        ax.scatter(center_coord[0], center_coord[1], c=[colors[idx]], marker="s", s=280,
                   zorder=3, edgecolors='#1a1a1a', linewidths=2, label=f"Center {center_id}")

    # Plot main depot
    ax.scatter(depot_coord[0], depot_coord[1],
               c="#E63946", marker="*", s=2800,
               zorder=5, label="Depot",
               edgecolors='#A00A17', linewidths=2.5)

    annotation_text = (
        f'Route: {" → ".join(map(str, [0] + route_sequence + [0]))}\n'
        f'Distance: {total_distance:.2f}'
    )
    ax.text(0.02, 0.98, annotation_text,
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            family='monospace', weight='bold',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='white', alpha=0.92,
                      edgecolor='#2E86AB', linewidth=2))

    ax.set_title("Stage 1: Cluster Center Route Planning", fontsize=15, fontweight='bold', pad=20)
    ax.set_xlabel("X-coordinate", fontsize=12, weight='bold')
    ax.set_ylabel("Y-coordinate", fontsize=12, weight='bold')
    ax.legend(frameon=True, loc='upper right', fontsize=11, edgecolor='#1a1a1a', fancybox=True)
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
    ax.set_facecolor('#FAFAFA')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_stage2_alns(stage2_routes, stage1_centers, stage2_centers_by_cluster,
                     data, cluster_info=None, save_path=None, show=False):
    """Plot Stage 2 ALNS routes with DBSCAN cluster regions highlighted"""
    fig, ax = plt.subplots(figsize=(14, 10))

    n_clusters = len(stage1_centers)
    cluster_colors = plt.cm.Set1(np.linspace(0, 1, max(n_clusters, 1)))
    stage2_color_maps = _get_stage2_color_maps(n_clusters)

    # Build mappings
    route_to_cluster, customer_to_stage2_id, stage2_counts = _build_stage2_maps(
        stage2_routes, stage1_centers, data, cluster_info)

    # Plot background
    customer_coords = [data["node_coord"][i] for i in range(1, data["dimension"])]
    if customer_coords:
        customer_x = [coord[0] for coord in customer_coords]
        customer_y = [coord[1] for coord in customer_coords]
        ax.scatter(customer_x, customer_y, c='lightgray', s=12, zorder=0, alpha=0.08)

    # Draw DBSCAN regions and routes
    _draw_dbscan_regions(ax, cluster_info, data, stage1_centers, stage2_counts,
                         stage2_color_maps, n_clusters)

    _draw_stage2_routes(ax, stage2_routes, stage1_centers, data, route_to_cluster,
                        customer_to_stage2_id, stage2_counts, stage2_color_maps, n_clusters)

    _add_demand_labels(ax, cluster_info, data, stage2_counts, stage2_color_maps, n_clusters)

    # Plot local depots
    for cluster_id, center in stage1_centers.items():
        ax.scatter(center[0], center[1], c=[cluster_colors[cluster_id % n_clusters]],
                   marker="D", s=350, zorder=4,
                   edgecolors='darkred', linewidths=2)

    # Plot main depot
    depot_coord = data["node_coord"][0]
    ax.scatter(depot_coord[0], depot_coord[1],
               c="#E63946", marker="*", s=2200,
               zorder=5, label="Main Depot (0)",
               edgecolors='#A00A17', linewidths=2.5)

    # Statistics box
    total_customers = sum(len(route) for route in stage2_routes)
    total_demand = sum(data["demand"][c] for route in stage2_routes for c in route)

    stats_text = (f'Routes: {len(stage2_routes)} | '
                  f'Customers: {total_customers} | '
                  f'Total Demand: {total_demand}')

    ax.text(0.02, 0.98, stats_text,
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            family='monospace', weight='bold',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='white', alpha=0.92,
                      edgecolor='#2E86AB', linewidth=2))

    ax.set_title("Stage 2: Intra-cluster Routing with DBSCAN Clustering",
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel("X-coordinate", fontsize=12, weight='bold')
    ax.set_ylabel("Y-coordinate", fontsize=12, weight='bold')

    # Enhanced legend with DBSCAN sub-cluster counts
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D([0], [0], marker='D', color='w', markerfacecolor='orange',
               markersize=8, label='Local Depot K', markeredgecolor='darkred', markeredgewidth=2),
        Line2D([0], [0], color='blue', linewidth=2.5, linestyle='-', alpha=0.3,
               label='DBSCAN Cluster Region'),
        Line2D([0], [0], color='#2E86AB', linewidth=2, label='Routes'),
    ]

    # Add DBSCAN sub-cluster statistics per Local Depot K
    legend_elements.append(Line2D([0], [0], color='none', label=''))  # Separator
    legend_elements.append(Line2D([0], [0], color='none', label='DBSCAN Sub-clusters per K:'))

    # Sort and add statistics
    for stage1_id in sorted(stage2_counts.keys()):
        n_subclusters = stage2_counts[stage1_id]
        stage1_color = cluster_colors[stage1_id % n_clusters]
        legend_elements.append(
            Line2D([0], [0], marker='s', color='w',
                   markerfacecolor=stage1_color, markersize=8,
                   label=f"  K{stage1_id}: {n_subclusters} clusters",
                   markeredgecolor='darkgray', markeredgewidth=1)
        )

    ax.legend(handles=legend_elements, loc='upper right', fontsize=9,
              edgecolor='#1a1a1a', fancybox=True, framealpha=0.95)

    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
    ax.set_facecolor('#FAFAFA')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_combined_two_stage(stage2_routes, stage1_centers, data, cluster_info=None,
                            save_path=None, show=False):
    """Plot combined Stage 1 and Stage 2 visualization"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))

    depot_coord = data["node_coord"][0]
    n_clusters = len(stage1_centers)
    cluster_colors = plt.cm.Set1(np.linspace(0, 1, max(n_clusters, 1)))

    # ==================== STAGE 1 ====================
    route_sequence, path_coords, total_distance_s1 = _calculate_stage1_route(
        depot_coord, stage1_centers)

    path_x = [coord[0] for coord in path_coords]
    path_y = [coord[1] for coord in path_coords]

    # Plot background customers
    customer_coords = [data["node_coord"][i] for i in range(1, data["dimension"])]
    if customer_coords:
        customer_x = [coord[0] for coord in customer_coords]
        customer_y = [coord[1] for coord in customer_coords]
        ax1.scatter(customer_x, customer_y, c='lightgray', s=12, zorder=0, alpha=0.08)

    # Draw main route path
    ax1.plot(path_x, path_y, color='#2E86AB', linewidth=3.5, linestyle='-',
             alpha=0.9, marker='o', markersize=9, markerfacecolor='white',
             markeredgecolor='#2E86AB', markeredgewidth=2.5, zorder=3)

    # Add directional arrows
    for i in range(len(path_coords) - 1):
        dx = path_x[i + 1] - path_x[i]
        dy = path_y[i + 1] - path_y[i]
        if dx != 0 or dy != 0:
            ax1.arrow(path_x[i] + 0.25 * dx, path_y[i] + 0.25 * dy,
                      0.5 * dx, 0.5 * dy, head_width=2.2, head_length=1.8,
                      fc='#2E86AB', ec='#2E86AB', alpha=0.8, zorder=4, linewidth=2.5)

    # Plot cluster centers
    for cluster_id, center_coord in stage1_centers.items():
        ax1.scatter(center_coord[0], center_coord[1],
                    c=[cluster_colors[cluster_id % n_clusters]], marker="s", s=280,
                    zorder=3, edgecolors='#1a1a1a', linewidths=2,
                    label=f"Center K{cluster_id}")

    # Plot main depot
    ax1.scatter(depot_coord[0], depot_coord[1],
                c="#E63946", marker="*", s=2800,
                zorder=5, label="Main Depot",
                edgecolors='#A00A17', linewidths=2.5)

    annotation_text_s1 = (
        f'Route: {" → ".join(map(str, [0] + route_sequence + [0]))}\n'
        f'Distance: {total_distance_s1:.2f}'
    )
    ax1.text(0.02, 0.98, annotation_text_s1,
             transform=ax1.transAxes, fontsize=10, verticalalignment='top',
             family='monospace', weight='bold',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='white', alpha=0.92,
                       edgecolor='#2E86AB', linewidth=2))

    ax1.set_title("Stage 1: Cluster Center Route Planning", fontsize=14, fontweight='bold', pad=15)
    ax1.set_xlabel("X-coordinate", fontsize=11, weight='bold')
    ax1.set_ylabel("Y-coordinate", fontsize=11, weight='bold')
    ax1.legend(frameon=True, loc='upper right', fontsize=9, edgecolor='#1a1a1a', fancybox=True)
    ax1.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
    ax1.set_facecolor('#FAFAFA')

    # ==================== STAGE 2 ====================
    stage2_color_maps = _get_stage2_color_maps(n_clusters)
    route_to_cluster, customer_to_stage2_id, stage2_counts = _build_stage2_maps(
        stage2_routes, stage1_centers, data, cluster_info)

    _draw_dbscan_regions(ax2, cluster_info, data, stage1_centers, stage2_counts,
                         stage2_color_maps, n_clusters)

    _draw_stage2_routes(ax2, stage2_routes, stage1_centers, data, route_to_cluster,
                        customer_to_stage2_id, stage2_counts, stage2_color_maps, n_clusters)

    _add_demand_labels(ax2, cluster_info, data, stage2_counts, stage2_color_maps, n_clusters)

    # Plot local depots
    for cluster_id, center in stage1_centers.items():
        ax2.scatter(center[0], center[1], c=[cluster_colors[cluster_id % n_clusters]],
                    marker="D", s=420, zorder=6, label=f"Depot K{cluster_id}",
                    edgecolors='darkred', linewidths=2.5)

    # Plot main depot
    ax2.scatter(depot_coord[0], depot_coord[1],
                c="gray", marker="*", s=1200,
                zorder=4, label="Main Depot",
                edgecolors='darkgray', linewidths=2, alpha=0.4)

    # Statistics box
    total_customers = sum(len(route) for route in stage2_routes)
    total_demand = sum(data["demand"][c] for route in stage2_routes for c in route)

    stats_text = (f'Routes: {len(stage2_routes)} | '
                  f'Customers: {total_customers} | '
                  f'Total Demand: {total_demand}')

    ax2.text(0.02, 0.98, stats_text,
             transform=ax2.transAxes, fontsize=10, verticalalignment='top',
             family='monospace', weight='bold',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='white', alpha=0.92,
                       edgecolor='#2E86AB', linewidth=2))

    ax2.set_title("Stage 2: Intra-cluster Routing with DBSCAN Clustering",
                  fontsize=14, fontweight='bold', pad=15)
    ax2.set_xlabel("X-coordinate", fontsize=11, weight='bold')
    ax2.set_ylabel("Y-coordinate", fontsize=11, weight='bold')

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='D', color='w', markerfacecolor='orange',
               markersize=8, label='Local Depot K', markeredgecolor='darkred', markeredgewidth=2),
        Line2D([0], [0], color='blue', linewidth=2.5, linestyle='-',
               label='DBSCAN Cluster Region'),
        Line2D([0], [0], color='#2E86AB', linewidth=2, label='Routes'),
    ]
    ax2.legend(handles=legend_elements, loc='upper right', fontsize=9,
               edgecolor='#1a1a1a', fancybox=True)
    ax2.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
    ax2.set_facecolor('#FAFAFA')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_integrated_two_stage(stage2_routes, stage1_centers, data, cluster_info=None,
                              save_path=None, show=False):
    """Plot integrated Stage 1 and Stage 2 visualization in a single figure"""
    fig, ax = plt.subplots(figsize=(16, 12))

    depot_coord = data["node_coord"][0]
    n_clusters = len(stage1_centers)
    cluster_colors = plt.cm.Set1(np.linspace(0, 1, max(n_clusters, 1)))

    # ==================== STAGE 1 ====================
    route_sequence, path_coords, total_distance_s1 = _calculate_stage1_route(
        depot_coord, stage1_centers)

    # ==================== STAGE 2 SETUP ====================
    stage2_color_maps = _get_stage2_color_maps(n_clusters)
    route_to_cluster, customer_to_stage2_id, stage2_counts = _build_stage2_maps(
        stage2_routes, stage1_centers, data, cluster_info)

    # ==================== DRAWING ====================

    # Plot background customers
    customer_coords = [data["node_coord"][i] for i in range(1, data["dimension"])]
    if customer_coords:
        customer_x = [coord[0] for coord in customer_coords]
        customer_y = [coord[1] for coord in customer_coords]
        ax.scatter(customer_x, customer_y, c='lightgray', s=8, zorder=0, alpha=0.05)

    # Draw DBSCAN regions and Stage 2 routes
    _draw_dbscan_regions(ax, cluster_info, data, stage1_centers, stage2_counts,
                         stage2_color_maps, n_clusters)

    _draw_stage2_routes(ax, stage2_routes, stage1_centers, data, route_to_cluster,
                        customer_to_stage2_id, stage2_counts, stage2_color_maps, n_clusters)

    _add_demand_labels(ax, cluster_info, data, stage2_counts, stage2_color_maps, n_clusters)

    # Draw Stage 1 main route with emphasis
    path_x = [coord[0] for coord in path_coords]
    path_y = [coord[1] for coord in path_coords]

    ax.plot(path_x, path_y, color='#E74C3C', linewidth=4, linestyle='-',
            alpha=0.85, marker='o', markersize=12, markerfacecolor='#FFE5CC',
            markeredgecolor='#E74C3C', markeredgewidth=2.5, zorder=3.5,
            label='Stage 1: Cluster Center Route')

    # Add Stage 1 directional arrows
    for i in range(len(path_coords) - 1):
        dx = path_x[i + 1] - path_x[i]
        dy = path_y[i + 1] - path_y[i]
        if dx != 0 or dy != 0:
            ax.arrow(path_x[i] + 0.25 * dx, path_y[i] + 0.25 * dy,
                     0.5 * dx, 0.5 * dy, head_width=2, head_length=1.5,
                     fc='#E74C3C', ec='#E74C3C', alpha=0.8, zorder=3.8, linewidth=2)

    # Plot local depots
    for cluster_id, center in stage1_centers.items():
        ax.scatter(center[0], center[1], c=[cluster_colors[cluster_id % n_clusters]],
                   marker="D", s=350, zorder=4,
                   edgecolors='darkred', linewidths=2)

    # Plot main depot
    ax.scatter(depot_coord[0], depot_coord[1],
               c="#E63946", marker="*", s=2200,
               zorder=5, label="Main Depot (0)",
               edgecolors='#A00A17', linewidths=2.5)

    # ==================== ANNOTATIONS ====================

    # Stage 1 Information Box
    s1_info = (
        "═══ STAGE 1: CLUSTER CENTER ROUTING ═══\n"
        f"Route: {' → '.join(map(str, [0] + route_sequence + [0]))}\n"
        f"Distance: {total_distance_s1:.2f}\n"
        f"Clusters: {len(stage1_centers)}"
    )
    ax.text(0.02, 0.98, s1_info,
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            family='monospace', weight='bold', color='#E74C3C',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='#FFE5CC', alpha=0.9,
                      edgecolor='#E74C3C', linewidth=2.5))

    # Stage 2 Statistics Box
    total_customers = sum(len(route) for route in stage2_routes)
    total_demand_s2 = sum(data["demand"][c] for route in stage2_routes for c in route)

    s2_info = (
        "═══ STAGE 2: INTRA-CLUSTER ROUTING ═══\n"
        f"Routes: {len(stage2_routes)}\n"
        f"Customers: {total_customers}\n"
        f"Total Demand: {total_demand_s2}"
    )
    ax.text(0.02, 0.82, s2_info,
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            family='monospace', weight='bold', color='#16A085',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='#D5F4E6', alpha=0.9,
                      edgecolor='#16A085', linewidth=2.5))

    # Legend with DBSCAN sub-cluster statistics
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='#E74C3C', linewidth=4, marker='o', markersize=10,
               label='Stage 1: Main Route (Cluster Centers)', markerfacecolor='#FFE5CC',
               markeredgecolor='#E74C3C', markeredgewidth=2),
        Line2D([0], [0], marker='D', color='w', markerfacecolor='orange',
               markersize=10, label='Local Depots K (Stage 1 Centers)',
               markeredgecolor='darkred', markeredgewidth=2),
        Line2D([0], [0], color='steelblue', linewidth=2, alpha=0.6,
               label='Stage 2: Intra-cluster Routes'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='steelblue',
               markersize=6, label='Customers', markeredgecolor='black', markeredgewidth=0.5, alpha=0.7),
        Line2D([0], [0], color='blue', linewidth=3, linestyle='-', alpha=0.3,
               label='Stage 2: DBSCAN Cluster Region'),
    ]

    # Add DBSCAN sub-cluster information
    legend_elements.append(Line2D([0], [0], color='none', label=''))  # Separator
    legend_elements.append(Line2D([0], [0], color='none', label='DBSCAN Sub-clusters per K:'))
    for stage1_id in sorted(stage2_counts.keys()):
        n_subclusters = stage2_counts[stage1_id]
        stage1_color = cluster_colors[stage1_id % n_clusters]
        legend_elements.append(
            Line2D([0], [0], marker='s', color='w',
                   markerfacecolor=stage1_color, markersize=8,
                   label=f"  K{stage1_id}: {n_subclusters} sub-clusters",
                   markeredgecolor='darkgray', markeredgewidth=1)
        )

    ax.legend(handles=legend_elements, loc='lower right', fontsize=10,
              edgecolor='#1a1a1a', fancybox=True, framealpha=0.95)

    ax.set_title(
        "Two-Stage Vehicle Routing Optimization\nStage 1: Inter-Cluster Planning | Stage 2: Intra-Cluster Optimization",
        fontsize=15, fontweight='bold', pad=20)
    ax.set_xlabel("X-coordinate", fontsize=12, weight='bold')
    ax.set_ylabel("Y-coordinate", fontsize=12, weight='bold')
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)
    ax.set_facecolor('#FAFAFA')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_clustering(data, cluster_info, save_path=None, show=False):
    """Plot clustering results"""
    if cluster_info is None:
        print("  No clustering information, skipping clustering visualization")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))

    stage1_clusters = cluster_info['stage1']
    stage2_clusters = cluster_info['stage2']
    n_stage1 = len(stage1_clusters)

    # Plot Stage 1 clustering
    colors1 = plt.cm.tab10(np.linspace(0, 1, n_stage1))

    for idx, (cluster_id, customers) in enumerate(stage1_clusters.items()):
        coords = [data["node_coord"][c] for c in customers]
        x = [coord[0] for coord in coords]
        y = [coord[1] for coord in coords]
        ax1.scatter(x, y, c=[colors1[idx]], s=100, label=f'Cluster {cluster_id}',
                    alpha=0.7, edgecolors='black', linewidths=1)

    depot_coord = data["node_coord"][0]
    ax1.scatter(depot_coord[0], depot_coord[1],
                c="red", marker="*", s=1000,
                zorder=3, label="Depot",
                edgecolors='darkred', linewidths=2)

    ax1.set_title(f"Stage 1: K-means++ Clustering ({n_stage1} clusters)", fontsize=14, fontweight='bold')
    ax1.set_xlabel("X-coordinate", fontsize=12)
    ax1.set_ylabel("Y-coordinate", fontsize=12)
    ax1.legend(frameon=True, loc='best', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Plot Stage 2 clustering with DBSCAN sub-cluster counts
    stage1_base_colors = plt.cm.tab10(np.linspace(0, 1, n_stage1))

    # Count DBSCAN sub-clusters per stage1 cluster
    stage2_subclusters_count = {}
    for (s1_id, s2_id) in stage2_clusters.keys():
        if s1_id not in stage2_subclusters_count:
            stage2_subclusters_count[s1_id] = 0
        stage2_subclusters_count[s1_id] += 1

    for (stage1_id, stage2_id), customers in stage2_clusters.items():
        base_color = stage1_base_colors[stage1_id]
        n_sub_clusters = stage2_subclusters_count[stage1_id]

        if n_sub_clusters > 1:
            brightness = 0.5 + 0.5 * (stage2_id / (n_sub_clusters - 1))
            sub_color = base_color * brightness
            sub_color[3] = 0.7
        else:
            sub_color = base_color

        coords = [data["node_coord"][c] for c in customers]
        x = [coord[0] for coord in coords]
        y = [coord[1] for coord in coords]

        ax2.scatter(x, y, c=[sub_color], s=100,
                    label=f'C{stage1_id}.{stage2_id}',
                    alpha=0.7, edgecolors='black', linewidths=1)

    ax2.scatter(depot_coord[0], depot_coord[1],
                c="red", marker="*", s=1000,
                zorder=3, label="Depot",
                edgecolors='darkred', linewidths=2)

    ax2.set_title(f"Stage 2: DBSCAN Sub-clustering ({len(stage2_clusters)} sub-clusters)",
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel("X-coordinate", fontsize=12)
    ax2.set_ylabel("Y-coordinate", fontsize=12)
    ax2.legend(frameon=True, loc='best', fontsize=8, ncol=2)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def plot_objectives(result, save_path=None, show=False, figsize=(12, 6)):
    """Plot objective function iteration curve"""
    fig, ax = plt.subplots(figsize=figsize)
    result.plot_objectives(ax=ax)
    ax.set_title("Objective function over iterations")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective Value")
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()