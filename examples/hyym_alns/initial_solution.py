"""
初始解生成模块
提供多种初始解生成策略
"""

import numpy as np
from cvrp_state import CvrpState


def euclidean_distance(coord1, coord2):
    """计算两点之间的欧氏距离"""
    return np.sqrt((coord1[0] - coord2[0]) ** 2 + (coord1[1] - coord2[1]) ** 2)


def neighbors_by_distance(customer, data):
    """获取客户的邻居（按距离排序）"""
    locations = np.argsort(data["edge_weight"][customer])
    return locations[locations != 0]


# ==================== K-means++ 聚类相关 ====================

def kmeans_plus_plus_init(coordinates, n_clusters, rng):
    """
    K-means++初始化算法

    参数:
        coordinates: 坐标列表 [(x, y), ...]
        n_clusters: 聚类数量
        rng: 随机数生成器

    返回:
        centers_idx: 初始聚类中心的索引列表
    """
    n_samples = len(coordinates)
    centers_idx = []

    # 随机选择第一个中心
    first_center = rng.integers(0, n_samples)
    centers_idx.append(first_center)

    # 选择剩余的中心
    for _ in range(n_clusters - 1):
        # 计算每个点到最近中心的距离
        distances = np.full(n_samples, np.inf)
        for i in range(n_samples):
            if i in centers_idx:
                distances[i] = 0
                continue
            min_dist = min(euclidean_distance(coordinates[i], coordinates[c])
                           for c in centers_idx)
            distances[i] = min_dist

        # 基于距离的概率选择下一个中心
        distances_squared = distances ** 2
        probabilities = distances_squared / distances_squared.sum()
        next_center = rng.choice(n_samples, p=probabilities)
        centers_idx.append(next_center)

    return centers_idx


def kmeans_clustering(customer_ids, coordinates, n_clusters, max_iters=100, rng=None):
    """
    使用K-means++进行聚类

    参数:
        customer_ids: 客户ID列表
        coordinates: 客户坐标列表 [(x, y), ...]
        n_clusters: 聚类数量
        max_iters: 最大迭代次数
        rng: 随机数生成器

    返回:
        clusters: 字典 {cluster_id: [customer_ids]}
    """
    if rng is None:
        rng = np.random.default_rng()

    n_samples = len(customer_ids)
    if n_clusters >= n_samples:
        # 如果聚类数大于等于样本数，每个样本单独成类
        return {i: [customer_ids[i]] for i in range(n_samples)}

    # K-means++初始化
    center_indices = kmeans_plus_plus_init(coordinates, n_clusters, rng)
    centers = [coordinates[idx] for idx in center_indices]

    # 迭代聚类
    labels = np.zeros(n_samples, dtype=int)
    for iteration in range(max_iters):
        # 分配每个点到最近的中心
        old_labels = labels.copy()
        for i in range(n_samples):
            distances = [euclidean_distance(coordinates[i], center)
                         for center in centers]
            labels[i] = np.argmin(distances)

        # 如果标签不再变化，停止迭代
        if np.all(labels == old_labels):
            break

        # 更新聚类中心
        for k in range(n_clusters):
            cluster_points = [coordinates[i] for i in range(n_samples)
                              if labels[i] == k]
            if cluster_points:
                centers[k] = np.mean(cluster_points, axis=0)

    # 将结果转换为字典格式
    clusters = {}
    for k in range(n_clusters):
        cluster_customers = [customer_ids[i] for i in range(n_samples)
                             if labels[i] == k]
        if cluster_customers:
            clusters[k] = cluster_customers

    return clusters


# ==================== DBSCAN 聚类相关 ====================

def dbscan_clustering(customer_ids, coordinates, eps=None, min_samples=2):
    """
    使用DBSCAN进行基于密度的聚类

    参数:
        customer_ids: 客户ID列表
        coordinates: 客户坐标列表 [(x, y), ...]
        eps: 邻域半径，None表示自动计算
        min_samples: 核心点的最小邻居数

    返回:
        clusters: 字典 {cluster_id: [customer_ids]}
        noise: 噪声点列表 [customer_ids]
    """
    n_samples = len(customer_ids)

    # 自动计算eps（使用平均最近邻距离的某个倍数）
    if eps is None:
        # 计算每个点到最近邻的距离
        nearest_distances = []
        for i in range(n_samples):
            min_dist = float('inf')
            for j in range(n_samples):
                if i != j:
                    dist = euclidean_distance(coordinates[i], coordinates[j])
                    if dist < min_dist:
                        min_dist = dist
            nearest_distances.append(min_dist)

        # eps设为平均最近邻距离的1.5倍
        eps = np.mean(nearest_distances) * 1.5
        print(f"    自动计算的eps: {eps:.2f} (平均最近邻距离: {np.mean(nearest_distances):.2f})")

    # 标记数组: -1表示未访问, -2表示噪声, >=0表示簇ID
    labels = np.full(n_samples, -1, dtype=int)
    cluster_id = 0

    def range_query(point_idx):
        """查找点的eps邻域内的所有点"""
        neighbors = []
        for i in range(n_samples):
            if euclidean_distance(coordinates[point_idx], coordinates[i]) <= eps:
                neighbors.append(i)
        return neighbors

    def expand_cluster(point_idx, neighbors, cluster_id):
        """扩展簇"""
        labels[point_idx] = cluster_id

        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]

            # 如果是噪声点，改为边界点
            if labels[neighbor_idx] == -2:
                labels[neighbor_idx] = cluster_id

            # 如果未访问
            elif labels[neighbor_idx] == -1:
                labels[neighbor_idx] = cluster_id
                neighbor_neighbors = range_query(neighbor_idx)

                # 如果是核心点，将其邻居加入队列
                if len(neighbor_neighbors) >= min_samples:
                    neighbors.extend([n for n in neighbor_neighbors if n not in neighbors])

            i += 1

    # DBSCAN主循环
    for point_idx in range(n_samples):
        if labels[point_idx] != -1:  # 已访问
            continue

        neighbors = range_query(point_idx)

        if len(neighbors) < min_samples:
            # 标记为噪声
            labels[point_idx] = -2
        else:
            # 扩展新簇
            expand_cluster(point_idx, neighbors, cluster_id)
            cluster_id += 1

    # 将结果转换为字典格式
    clusters = {}
    noise = []

    for k in range(cluster_id):
        cluster_customers = [customer_ids[i] for i in range(n_samples)
                             if labels[i] == k]
        if cluster_customers:
            clusters[k] = cluster_customers

    # 收集噪声点
    noise = [customer_ids[i] for i in range(n_samples) if labels[i] == -2]

    return clusters, noise


def nearest_neighbor_for_cluster(cluster_customers, depot_coord, customer_coords,
                                 demands, capacity):
    """
    对单个聚类使用最近邻算法生成路径

    参数:
        cluster_customers: 聚类中的客户ID列表
        depot_coord: 仓库坐标
        customer_coords: 所有客户坐标字典
        demands: 需求字典
        capacity: 车辆容量

    返回:
        routes: 路径列表
    """
    routes = []
    unvisited = set(cluster_customers)

    while unvisited:
        route = []
        route_demand = 0
        current_coord = depot_coord

        while unvisited:
            # 找到距离当前位置最近的未访问客户
            nearest = None
            min_distance = float('inf')

            for customer in unvisited:
                dist = euclidean_distance(current_coord, customer_coords[customer])
                if dist < min_distance:
                    min_distance = dist
                    nearest = customer

            if nearest is None:
                break

            # 检查容量约束
            if route_demand + demands[nearest] > capacity:
                break

            route.append(nearest)
            unvisited.remove(nearest)
            route_demand += demands[nearest]
            current_coord = customer_coords[nearest]

        if route:
            routes.append(route)

    return routes


# ==================== 初始解生成策略 ====================

def create_initial_solution_nearest_neighbor(data):
    """
    策略1: 使用传统最近邻算法创建初始解

    算法流程:
    1. 从仓库出发
    2. 每次选择距离当前位置最近的未访问客户
    3. 检查容量约束
    4. 直到所有客户都被访问

    参数:
        data: 问题数据

    返回:
        tuple: (CvrpState, None) - 初始解状态和聚类信息(None表示无聚类)
    """
    routes = []
    unvisited = set(range(1, data["dimension"]))

    while unvisited:
        route = [0]  # 从仓库出发
        route_demand = 0

        while unvisited:
            current = route[-1]
            # 找到最近的未访问客户
            nearest = next(
                (nb for nb in neighbors_by_distance(current, data) if nb in unvisited),
                None
            )
            if not nearest:
                break

            # 检查容量约束
            if route_demand + data["demand"][nearest] > data["capacity"]:
                break

            route.append(nearest)
            unvisited.remove(nearest)
            route_demand += data["demand"][nearest]

        # 移除depot，只保留客户
        routes.append(route[1:])

    return CvrpState(routes, data), None


def create_initial_solution_kmeans_dbscan(data, n_clusters_stage1=None,
                                          dbscan_eps=None, dbscan_min_samples=2,
                                          seed=1234):
    """
    策略2: 使用两阶段聚类算法创建初始解
    - 第一阶段: K-means++聚类
    - 第二阶段: DBSCAN密度聚类

    参数:
        data: 问题数据
        n_clusters_stage1: 第一阶段K-means聚类数量，默认为 sqrt(客户数)
        dbscan_eps: DBSCAN邻域半径，None表示自动计算
        dbscan_min_samples: DBSCAN核心点最小邻居数
        seed: 随机种子

    返回:
        tuple: (CvrpState, cluster_info) - 初始解状态和聚类信息
    """
    rng = np.random.default_rng(seed)

    # 准备数据
    customer_ids = list(range(1, data["dimension"]))
    customer_coords = {i: data["node_coord"][i] for i in customer_ids}
    depot_coord = data["node_coord"][0]
    coordinates = [customer_coords[i] for i in customer_ids]

    # 确定聚类数量
    n_customers = len(customer_ids)
    if n_clusters_stage1 is None:
        n_clusters_stage1 = max(2, int(np.sqrt(n_customers)))

    print(f"第一阶段 (K-means++): {n_clusters_stage1} 个簇")

    # ===== 第一阶段: K-means++聚类 =====
    stage1_clusters = kmeans_clustering(customer_ids, coordinates,
                                        n_clusters_stage1, rng=rng)

    print(f"第一阶段完成，生成 {len(stage1_clusters)} 个簇")
    for cluster_id, customers in stage1_clusters.items():
        print(f"  簇 {cluster_id}: {len(customers)} 个客户")

    # 存储聚类信息
    cluster_info = {
        'stage1': stage1_clusters,
        'stage2': {},
        'noise': []  # 存储噪声点
    }

    # ===== 第二阶段: DBSCAN聚类和路径生成 =====
    all_routes = []
    total_noise_points = []

    for cluster_id, cluster_customers in stage1_clusters.items():
        cluster_size = len(cluster_customers)

        if cluster_size <= 3:
            # 如果簇太小，直接使用最近邻
            print(f"簇 {cluster_id}: 簇太小，直接使用最近邻算法 ({cluster_size} 个客户)")
            routes = nearest_neighbor_for_cluster(
                cluster_customers, depot_coord, customer_coords,
                data["demand"], data["capacity"]
            )
            all_routes.extend(routes)
            cluster_info['stage2'][(cluster_id, 0)] = cluster_customers
        else:
            # 第二阶段: DBSCAN聚类
            print(f"簇 {cluster_id}: 使用DBSCAN进行密度聚类")
            cluster_coords = [customer_coords[c] for c in cluster_customers]

            stage2_clusters, noise = dbscan_clustering(
                cluster_customers, cluster_coords,
                eps=dbscan_eps, min_samples=dbscan_min_samples
            )

            print(f"  DBSCAN完成: {len(stage2_clusters)} 个子簇, {len(noise)} 个噪声点")

            # 对每个DBSCAN子簇使用最近邻算法
            for sub_cluster_id, sub_cluster_customers in stage2_clusters.items():
                routes = nearest_neighbor_for_cluster(
                    sub_cluster_customers, depot_coord, customer_coords,
                    data["demand"], data["capacity"]
                )
                all_routes.extend(routes)
                cluster_info['stage2'][(cluster_id, sub_cluster_id)] = sub_cluster_customers
                print(f"    子簇 {sub_cluster_id}: {len(sub_cluster_customers)} 个客户, 生成 {len(routes)} 条路径")

            # 处理噪声点
            if noise:
                print(f"    处理 {len(noise)} 个噪声点")
                routes = nearest_neighbor_for_cluster(
                    noise, depot_coord, customer_coords,
                    data["demand"], data["capacity"]
                )
                all_routes.extend(routes)
                # 将噪声点作为特殊簇记录
                cluster_info['stage2'][(cluster_id, -1)] = noise
                total_noise_points.extend(noise)
                print(f"    噪声点生成 {len(routes)} 条路径")

    cluster_info['noise'] = total_noise_points
    print(f"初始解生成完成: 共 {len(all_routes)} 条路径")
    if total_noise_points:
        print(f"  包含 {len(total_noise_points)} 个噪声点")

    return CvrpState(all_routes, data=data), cluster_info


# ==================== 初始解生成器工厂 ====================

class InitialSolutionGenerator:
    """初始解生成器工厂类"""

    @staticmethod
    def create(strategy='nearest_neighbor', **kwargs):
        """
        创建初始解

        参数:
            strategy: 策略名称
                - 'nearest_neighbor': 传统最近邻算法
                - 'kmeans_dbscan': K-means++ + DBSCAN两阶段聚类
            **kwargs: 策略相关参数

        返回:
            tuple: (CvrpState, cluster_info) - 初始解状态和聚类信息
        """
        data = kwargs.get('data')
        if data is None:
            raise ValueError("必须提供 'data' 参数")

        if strategy == 'nearest_neighbor':
            return create_initial_solution_nearest_neighbor(data)

        elif strategy == 'kmeans_dbscan':
            return create_initial_solution_kmeans_dbscan(
                data,
                n_clusters_stage1=kwargs.get('n_clusters_stage1'),
                dbscan_eps=kwargs.get('dbscan_eps'),
                dbscan_min_samples=kwargs.get('dbscan_min_samples', 2),
                seed=kwargs.get('seed', 1234)
            )

        else:
            raise ValueError(f"未知的初始解生成策略: {strategy}")