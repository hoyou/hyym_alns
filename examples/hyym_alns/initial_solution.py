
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


def create_initial_solution_kmeans(data, n_clusters_stage1=None,
                                   n_clusters_stage2=None, seed=1234):
    """
    策略2: 使用两阶段K-means++聚类和最近邻算法创建初始解

    算法流程:
    阶段1: 将所有客户聚类成大簇
    阶段2: 对每个大簇再次聚类成小簇，然后对每个小簇使用最近邻算法

    参数:
        data: 问题数据
        n_clusters_stage1: 第一阶段聚类数量，默认为 sqrt(客户数)
        n_clusters_stage2: 第二阶段每个簇的聚类数量，默认为 sqrt(簇大小)
        seed: 随机种子

    返回:
        tuple: (CvrpState, cluster_info) - 初始解状态和聚类信息
            cluster_info = {
                'stage1': {cluster_id: [customer_ids]},
                'stage2': {(stage1_id, stage2_id): [customer_ids]}
            }
    """
    rng = np.random.default_rng(seed)

    # 准备数据
    customer_ids = list(range(1, data["dimension"]))  # 排除depot
    customer_coords = {i: data["node_coord"][i] for i in customer_ids}
    depot_coord = data["node_coord"][0]
    coordinates = [customer_coords[i] for i in customer_ids]

    # 确定聚类数量
    n_customers = len(customer_ids)
    if n_clusters_stage1 is None:
        n_clusters_stage1 = max(2, int(np.sqrt(n_customers)))

    print(f"第一阶段聚类配置: {n_clusters_stage1} 个簇 "
          f"{'(自动计算)' if n_clusters_stage1 == max(2, int(np.sqrt(n_customers))) else '(手动设置)'}")
    print(f"第一阶段: 将 {n_customers} 个客户聚类成 {n_clusters_stage1} 个簇")

    # ===== 第一阶段聚类 =====
    stage1_clusters = kmeans_clustering(customer_ids, coordinates,
                                       n_clusters_stage1, rng=rng)

    print(f"第一阶段完成，生成 {len(stage1_clusters)} 个簇")
    for cluster_id, customers in stage1_clusters.items():
        print(f"  簇 {cluster_id}: {len(customers)} 个客户")

    # 存储聚类信息
    cluster_info = {
        'stage1': stage1_clusters,
        'stage2': {}
    }

    # ===== 第二阶段聚类和路径生成 =====
    all_routes = []

    for cluster_id, cluster_customers in stage1_clusters.items():
        cluster_size = len(cluster_customers)

        # 确定第二阶段聚类数量
        if n_clusters_stage2 is None:
            n_sub_clusters = max(1, int(np.sqrt(cluster_size)))
        else:
            n_sub_clusters = min(n_clusters_stage2, cluster_size)

        if cluster_size <= n_sub_clusters:
            # 如果簇太小，直接使用最近邻
            print(f"簇 {cluster_id}: 直接使用最近邻算法 ({cluster_size} 个客户)")
            routes = nearest_neighbor_for_cluster(
                cluster_customers, depot_coord, customer_coords,
                data["demand"], data["capacity"]
            )
            all_routes.extend(routes)
            # 记录为单一子簇
            cluster_info['stage2'][(cluster_id, 0)] = cluster_customers
        else:
            # 第二阶段聚类
            print(f"簇 {cluster_id}: 第二阶段聚类成 {n_sub_clusters} 个子簇")
            cluster_coords = [customer_coords[c] for c in cluster_customers]
            stage2_clusters = kmeans_clustering(
                cluster_customers, cluster_coords,
                n_sub_clusters, rng=rng
            )

            # 对每个子簇使用最近邻算法
            for sub_cluster_id, sub_cluster_customers in stage2_clusters.items():
                routes = nearest_neighbor_for_cluster(
                    sub_cluster_customers, depot_coord, customer_coords,
                    data["demand"], data["capacity"]
                )
                all_routes.extend(routes)
                # 记录子簇信息
                cluster_info['stage2'][(cluster_id, sub_cluster_id)] = sub_cluster_customers
                print(f"  子簇 {sub_cluster_id}: 生成 {len(routes)} 条路径")

    print(f"初始解生成完成: 共 {len(all_routes)} 条路径")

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
                - 'kmeans': 两阶段K-means++聚类算法
            **kwargs: 策略相关参数

        返回:
            tuple: (CvrpState, cluster_info) - 初始解状态和聚类信息
        """
        data = kwargs.get('data')
        if data is None:
            raise ValueError("必须提供 'data' 参数")

        if strategy == 'nearest_neighbor':
            return create_initial_solution_nearest_neighbor(data)

        elif strategy == 'kmeans':
            return create_initial_solution_kmeans(
                data,
                n_clusters_stage1=kwargs.get('n_clusters_stage1'),
                n_clusters_stage2=kwargs.get('n_clusters_stage2'),
                seed=kwargs.get('seed', 1234)
            )

        else:
            raise ValueError(f"未知的初始解生成策略: {strategy}")