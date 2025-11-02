"""
Initial solution generation module
Provides multiple initial solution generation strategies
"""

import numpy as np
from cvrp_state import CvrpState


def euclidean_distance(coord1, coord2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((coord1[0] - coord2[0]) ** 2 + (coord1[1] - coord2[1]) ** 2)


def neighbors_by_distance(customer, data):
    """Get customer neighbors sorted by distance"""
    locations = np.argsort(data["edge_weight"][customer])
    return locations[locations != 0]


def euclidean_distance(coord1, coord2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((coord1[0] - coord2[0]) ** 2 + (coord1[1] - coord2[1]) ** 2)


def neighbors_by_distance(customer, data):
    """Get customer neighbors sorted by distance"""
    locations = np.argsort(data["edge_weight"][customer])
    return locations[locations != 0]


# ==================== DTW Distance Calculation ====================

def _try_import_dtw():
    """尝试导入DTW库，返回可用的实现"""
    try:
        from dtaidistance import dtw
        return dtw, 'dtaidistance'
    except ImportError:
        try:
            from fastdtw import fastdtw
            from scipy.spatial.distance import euclidean
            return fastdtw, 'fastdtw'
        except ImportError:
            return None, 'numpy'


DTW_LIB, DTW_TYPE = _try_import_dtw()


def dtw_distance(time_seq1, time_seq2):
    """
    计算DTW距离（动态时间规整）

    Parameters:
        time_seq1, time_seq2: 时间序列 (1D数组)

    Returns:
        距离值
    """
    time_seq1 = np.asarray(time_seq1, dtype=float)
    time_seq2 = np.asarray(time_seq2, dtype=float)

    if DTW_TYPE == 'dtaidistance':
        try:
            distance = DTW_LIB.distance(time_seq1, time_seq2)
            return float(distance)
        except Exception:
            pass

    elif DTW_TYPE == 'fastdtw':
        try:
            from scipy.spatial.distance import euclidean as scipy_euclidean
            distance, _ = DTW_LIB(time_seq1, time_seq2, dist=scipy_euclidean)
            return float(distance)
        except Exception:
            pass

    # 备选：使用简单的欧式距离
    return float(np.linalg.norm(time_seq1 - time_seq2))


def calculate_time_sequence(customer_id, data):
    """
    提取客户的时间序列特征

    Parameters:
        customer_id: 客户ID
        data: 问题数据

    Returns:
        time_features: [ready_time, service_time, due_date] 的归一化序列
    """
    ready_time = data.get("ready_time", {}).get(customer_id, 0)
    service_time = data.get("service_time", {}).get(customer_id, 0)
    due_date = data.get("due_date", {}).get(customer_id, 1000)

    # 创建时间序列特征
    time_features = np.array([ready_time, service_time, due_date], dtype=float)

    # 归一化
    max_val = np.max(time_features)
    if max_val > 0:
        time_features = time_features / max_val

    return time_features


def calculate_hybrid_distance(customer_i, customer_j, coordinates, data,
                              spatial_weight=0.6, temporal_weight=0.4):
    """
    计算混合距离：加权欧式距离 + DTW时间相似性

    Parameters:
        customer_i, customer_j: 客户ID
        coordinates: 坐标字典 {customer_id: (x, y)}
        data: 问题数据
        spatial_weight: 空间距离权重 (0.0-1.0)
        temporal_weight: 时间相似性权重 (0.0-1.0)

    Returns:
        hybrid_distance: 混合距离值
    """
    # 1. 计算空间距离（欧式距离）
    spatial_dist = euclidean_distance(coordinates[customer_i], coordinates[customer_j])

    # 标准化空间距离到 [0, 1]
    # 使用动态范围而不是固定假设
    max_spatial = 1414.2
    spatial_dist_normalized = min(spatial_dist / max_spatial, 1.0)

    # 2. 计算时间相似性（DTW距离）
    time_seq_i = calculate_time_sequence(customer_i, data)
    time_seq_j = calculate_time_sequence(customer_j, data)
    temporal_dist = dtw_distance(time_seq_i, time_seq_j)

    # 标准化时间距离到 [0, 1]
    # ===== 改进：使用更灵活的标准化 =====
    temporal_dist_normalized = min(temporal_dist / 1.5, 1.0)  # 调整除数

    # 3. 计算加权混合距离
    hybrid_dist = (spatial_weight * spatial_dist_normalized +
                   temporal_weight * temporal_dist_normalized)

    return hybrid_dist


def adjust_eps_for_subclustering_v2(customer_ids, coordinates, data,
                                    target_clusters=3, max_attempts=10):
    """
    ===== 新方案：使用纯欧式距离的DBSCAN =====

    自适应调整eps，以获得期望数量的子聚簇
    放弃混合距离，仅使用欧式距离以获得更好的分簇效果

    Parameters:
        customer_ids: 客户ID列表
        coordinates: 坐标字典
        data: 问题数据
        target_clusters: 目标聚簇数量（约数）
        max_attempts: 最大尝试次数

    Returns:
        optimal_eps: 优化后的eps值
        clusters: 聚簇结果
        noise: 噪声点
    """
    n_samples = len(customer_ids)

    if n_samples < 4:
        return None, {0: customer_ids}, []

    print("      [EPS OPTIMIZATION v2] Computing Euclidean distance matrix...")

    # 计算纯欧式距离矩阵
    euclidean_distances = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            dist = euclidean_distance(coordinates[customer_ids[i]], coordinates[customer_ids[j]])
            euclidean_distances[i, j] = dist
            euclidean_distances[j, i] = dist

    # 获取所有非零距离用于分析
    flat_distances = euclidean_distances[np.triu_indices_from(euclidean_distances, k=1)]
    flat_distances = flat_distances[flat_distances > 0]

    if len(flat_distances) == 0:
        print("      [WARNING] All distances are zero!")
        return None, {0: customer_ids}, []

    # ===== 策略：使用更稀疏的百分位 =====
    percentiles = [10, 15, 20, 25, 30, 35, 40, 45, 50]  # 更多候选，重点在低端
    eps_candidates = np.percentile(flat_distances, percentiles)

    print(f"      Distance statistics (Euclidean only):")
    print(f"        Min: {np.min(flat_distances):.6f}")
    print(f"        Max: {np.max(flat_distances):.6f}")
    print(f"        Mean: {np.mean(flat_distances):.6f}")
    print(f"        Median: {np.median(flat_distances):.6f}")
    print(f"        10th percentile: {np.percentile(flat_distances, 10):.6f}")
    print(f"        25th percentile: {np.percentile(flat_distances, 25):.6f}")
    print(f"        50th percentile: {np.percentile(flat_distances, 50):.6f}")
    print(f"      Testing {len(eps_candidates)} eps candidates...")

    best_eps = None
    best_cluster_count = 1
    min_diff = float('inf')

    # ===== 快速DBSCAN测试 =====
    for eps in eps_candidates:
        labels = np.full(n_samples, -1, dtype=int)
        cluster_id = 0

        # 自适应min_samples
        if n_samples < 50:
            min_samples = 2
        elif n_samples < 100:
            min_samples = 3
        else:
            min_samples = max(3, n_samples // 30)

        # DBSCAN主循环
        for i in range(n_samples):
            if labels[i] != -1:
                continue

            # 范围查询
            neighbors = [j for j in range(n_samples) if euclidean_distances[i, j] <= eps]

            if len(neighbors) < min_samples:
                labels[i] = -2  # 噪声
            else:
                # 扩展聚簇
                labels[i] = cluster_id
                queue = list(neighbors)
                processed = set([i])

                while queue:
                    current_idx = queue.pop(0)
                    if current_idx in processed:
                        continue
                    processed.add(current_idx)

                    if labels[current_idx] == -2:
                        labels[current_idx] = cluster_id
                    elif labels[current_idx] == -1:
                        labels[current_idx] = cluster_id
                        current_neighbors = [j for j in range(n_samples)
                                             if euclidean_distances[current_idx, j] <= eps]

                        if len(current_neighbors) >= min_samples:
                            for neighbor in current_neighbors:
                                if neighbor not in processed:
                                    queue.append(neighbor)

                cluster_id += 1

        # 统计
        cluster_count = len(set(l for l in labels if l >= 0))
        noise_count = sum(1 for l in labels if l == -2)
        diff = abs(cluster_count - target_clusters)

        print(f"        eps={eps:.6f} → {cluster_count} clusters, {noise_count} noise (diff={diff})")

        # 选择最好的eps
        if cluster_count >= 2:  # 至少2个聚簇
            if diff < min_diff or (diff == min_diff and cluster_count > best_cluster_count):
                min_diff = diff
                best_eps = eps
                best_cluster_count = cluster_count

    print(f"      [RESULT] Best eps={best_eps:.6f} produces {best_cluster_count} clusters")

    # 如果还是找不到好的eps，使用更激进的策略
    if best_eps is None or best_cluster_count == 1:
        print(f"      [FALLBACK] No good eps found, using aggressive approach...")
        # 尝试更小的eps
        aggressive_eps = np.percentile(flat_distances, 15)
        print(f"      Using eps={aggressive_eps:.6f} (15th percentile)")
        best_eps = aggressive_eps

    # ===== 使用标准DBSCAN而不是混合DBSCAN =====
    print(f"      [FINAL] Running standard dbscan_clustering with eps={best_eps:.6f}...")

    # 将坐标转换为列表格式供DBSCAN使用
    coords_list = [coordinates[cid] for cid in customer_ids]

    clusters, noise = dbscan_clustering(
        customer_ids,
        coords_list,
        eps=best_eps,
        min_samples=2
    )

    actual_cluster_count = len(clusters)
    print(f"      [VERIFICATION] Target: {target_clusters}, Actual: {actual_cluster_count}")

    return best_eps, clusters, noise


def create_initial_solution_kmeans_dbscan(data, n_clusters_stage1=None,
                                          dbscan_eps=None, dbscan_min_samples=2,
                                          seed=1234, use_hybrid_dbscan=False,
                                          spatial_weight=0.6, temporal_weight=0.4):
    """
    Strategy 2: Two-stage clustering with K-means++ and DBSCAN

    Parameters:
        data: problem data
        n_clusters_stage1: stage 1 K-means cluster count (default: sqrt(customers))
        dbscan_eps: DBSCAN neighborhood radius (None for auto-calculation)
        dbscan_min_samples: DBSCAN minimum sample count
        seed: random seed
        use_hybrid_dbscan: use spatial + temporal similarity (default: False)
        spatial_weight: weight for spatial (Euclidean) distance (default: 0.6)
        temporal_weight: weight for temporal (DTW) similarity (default: 0.4)

    Returns:
        tuple: (CvrpState, cluster_info)
    """
    rng = np.random.default_rng(seed)

    # Prepare data
    customer_ids = list(range(1, data["dimension"]))
    customer_coords = {i: data["node_coord"][i] for i in customer_ids}
    depot_coord = data["node_coord"][0]
    coordinates = [customer_coords[i] for i in customer_ids]

    # Determine cluster count
    n_customers = len(customer_ids)
    if n_clusters_stage1 is None:
        n_clusters_stage1 = max(2, int(np.sqrt(n_customers)))

    print(f"Stage 1 (K-means++): {n_clusters_stage1} clusters")

    # Stage 1: K-means++ clustering
    stage1_clusters = kmeans_clustering(customer_ids, coordinates,
                                        n_clusters_stage1, rng=rng)

    print(f"Stage 1 complete: {len(stage1_clusters)} clusters")
    for cluster_id, customers in stage1_clusters.items():
        print(f"  Cluster {cluster_id}: {len(customers)} customers")

    # Store clustering info
    cluster_info = {
        'stage1': stage1_clusters,
        'stage2': {},
        'noise': [],
        'dbscan_eps': dbscan_eps,
        'use_hybrid': use_hybrid_dbscan,
    }

    # Stage 2: DBSCAN clustering
    print("\nStage 2 (DBSCAN Sub-clustering):")
    print("  ===== 注意：使用标准DBSCAN（纯欧式距离）而非混合DBSCAN =====")

    all_stage2_clusters = {}
    all_noise_points = []

    for cluster_id, cluster_customers in stage1_clusters.items():
        cluster_size = len(cluster_customers)

        if cluster_size <= 3:
            print(f"  Cluster {cluster_id}: too small, treating as single sub-cluster ({cluster_size} customers)")
            all_stage2_clusters[(cluster_id, 0)] = cluster_customers
        else:
            print(f"  Cluster {cluster_id}: DBSCAN sub-clustering ({cluster_size} customers)")
            cluster_coords = {c: customer_coords[c] for c in cluster_customers}

            # 使用新的自适应eps函数（纯欧式距离）
            target_clusters = max(2, min(8, cluster_size // 12))

            print(f"    Target sub-clusters: {target_clusters}")

            optimal_eps, stage2_clusters, noise = adjust_eps_for_subclustering_v2(
                cluster_customers,
                cluster_coords,
                data,
                target_clusters=target_clusters
            )

            # 将结果添加到all_stage2_clusters
            for sub_id, customers in stage2_clusters.items():
                all_stage2_clusters[(cluster_id, sub_id)] = customers

            if noise:
                all_noise_points.extend(noise)

            print(f"    → {len(stage2_clusters)} sub-clusters, {len(noise)} noise points")

    cluster_info['stage2'] = all_stage2_clusters
    cluster_info['noise'] = all_noise_points

    # Create initial routes
    all_routes = []
    for cluster_id, customers in all_stage2_clusters.items():
        stage1_id = cluster_id[0]
        stage1_center_coords = tuple(
            np.mean([customer_coords[c] for c in stage1_clusters[stage1_id]], axis=0)
        )
        routes = nearest_neighbor_for_cluster(
            customers, stage1_center_coords, customer_coords,
            data["demand"], data["capacity"]
        )
        all_routes.extend(routes)

    print(f"\nInitial solution generation complete:")
    print(f"  Total routes: {len(all_routes)}")
    print(f"  Total customers: {sum(len(route) for route in all_routes)}")
    print(f"  Clustering method: Standard DBSCAN (Euclidean distance only)")

    return CvrpState(all_routes, data=data), cluster_info

def adjust_eps_for_subclustering(customer_ids, coordinates, data,
                                 spatial_weight=0.6, temporal_weight=0.4,
                                 target_clusters=3, max_attempts=5):
    """
    自适应调整eps，以获得期望数量的子聚簇

    Parameters:
        customer_ids: 客户ID列表
        coordinates: 坐标字典
        data: 问题数据
        spatial_weight: 空间权重
        temporal_weight: 时间权重
        target_clusters: 目标聚簇数量（约数）
        max_attempts: 最大尝试次数

    Returns:
        optimal_eps: 优化后的eps值
        clusters: 聚簇结果
        noise: 噪声点
    """
    n_samples = len(customer_ids)

    if n_samples < 4:
        return None, {0: customer_ids}, []

    print("      [EPS OPTIMIZATION] Computing distance matrix...")

    # 计算距离矩阵
    hybrid_distances = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            dist = calculate_hybrid_distance(
                customer_ids[i], customer_ids[j],
                coordinates, data,
                spatial_weight=spatial_weight,
                temporal_weight=temporal_weight
            )
            hybrid_distances[i, j] = dist
            hybrid_distances[j, i] = dist

    # 获取所有非零距离用于分析
    flat_distances = hybrid_distances[np.triu_indices_from(hybrid_distances, k=1)]
    flat_distances = flat_distances[flat_distances > 0]

    if len(flat_distances) == 0:
        print("      [WARNING] All distances are zero!")
        return None, {0: customer_ids}, []

    # ===== 改进的eps候选选择 =====
    # 使用更宽的百分位范围以获得真正不同的eps值
    percentiles = [20, 30, 40, 50, 60, 70, 80]  # 更多的候选
    eps_candidates = np.percentile(flat_distances, percentiles)

    print(f"      Distance statistics:")
    print(f"        Min: {np.min(flat_distances):.6f}")
    print(f"        Max: {np.max(flat_distances):.6f}")
    print(f"        Mean: {np.mean(flat_distances):.6f}")
    print(f"        Median: {np.median(flat_distances):.6f}")
    print(f"        25th percentile: {np.percentile(flat_distances, 25):.6f}")
    print(f"        75th percentile: {np.percentile(flat_distances, 75):.6f}")
    print(f"      Testing {len(eps_candidates)} eps candidates...")

    best_eps = None
    best_cluster_count = 1
    min_diff = float('inf')
    results_log = []

    # ===== 改进的快速DBSCAN测试 =====
    for eps in eps_candidates:
        labels = np.full(n_samples, -1, dtype=int)
        cluster_id = 0

        # 更严格的min_samples
        min_samples = min(max(3, n_samples // 20), 5)  # 自适应min_samples

        # 使用与真实DBSCAN相同的逻辑
        for i in range(n_samples):
            if labels[i] != -1:
                continue

            # 范围查询：找到邻域内所有点
            neighbors = []
            for j in range(n_samples):
                if hybrid_distances[i, j] <= eps:
                    neighbors.append(j)

            # 检查是否为核心点
            if len(neighbors) >= min_samples:  # 使用自适应min_samples
                # 扩展聚簇
                labels[i] = cluster_id

                # BFS扩展
                queue = list(neighbors)
                processed = set([i])

                while queue:
                    current_idx = queue.pop(0)

                    if current_idx in processed:
                        continue
                    processed.add(current_idx)

                    if labels[current_idx] == -2:
                        labels[current_idx] = cluster_id
                    elif labels[current_idx] == -1:
                        labels[current_idx] = cluster_id

                        # 如果是核心点，继续扩展
                        current_neighbors = []
                        for k in range(n_samples):
                            if hybrid_distances[current_idx, k] <= eps:
                                current_neighbors.append(k)

                        if len(current_neighbors) >= min_samples:
                            for neighbor in current_neighbors:
                                if neighbor not in processed:
                                    queue.append(neighbor)

                cluster_id += 1
            else:
                labels[i] = -2  # 噪声点

        # 统计聚簇数
        cluster_count = len(set(l for l in labels if l >= 0))
        noise_count = sum(1 for l in labels if l == -2)

        diff = abs(cluster_count - target_clusters)
        results_log.append((eps, cluster_count, noise_count, diff))

        print(f"        eps={eps:.6f} → {cluster_count} clusters, {noise_count} noise (diff={diff})")

        # ===== 改进的最优值选择逻辑 =====
        # 倾向于选择产生更多聚簇的eps（宁可多分也不要少分）
        if cluster_count > 1:  # 优先选择能产生多个聚簇的
            if diff < min_diff or (diff == min_diff and cluster_count > best_cluster_count):
                min_diff = diff
                best_eps = eps
                best_cluster_count = cluster_count

    print(f"      [RESULT] Best eps={best_eps:.6f} produces {best_cluster_count} clusters")

    # 如果找不到好的eps，使用备选方案
    if best_eps is None or best_cluster_count == 1:
        print(f"      [WARNING] No good eps found, using 50th percentile as fallback")
        best_eps = np.percentile(flat_distances, 50)
        best_cluster_count = target_clusters  # 预期值

    # ===== 使用最佳eps进行最终聚簇 =====
    print(f"      [FINAL] Running dbscan_clustering_hybrid with eps={best_eps:.6f}...")
    clusters, noise = dbscan_clustering_hybrid(
        customer_ids, coordinates, data,
        eps=best_eps, min_samples=2,
        spatial_weight=spatial_weight,
        temporal_weight=temporal_weight,
        verbose=True
    )

    # 验证结果是否匹配
    actual_cluster_count = len(clusters)
    print(f"      [VERIFICATION] Expected: {best_cluster_count}, Actual: {actual_cluster_count}")

    if actual_cluster_count != best_cluster_count:
        print(f"      [WARNING] Cluster count mismatch!")

    return best_eps, clusters, noise


def dbscan_clustering_hybrid(customer_ids, coordinates, data, eps=None, min_samples=2,
                             spatial_weight=0.6, temporal_weight=0.4, verbose=False):
    """
    改进的DBSCAN聚类：同时考虑空间距离（欧式）和时间相似性（DTW）

    Parameters:
        customer_ids: 客户ID列表
        coordinates: 坐标字典 {customer_id: (x, y)}
        data: 问题数据（包含时间窗口信息）
        eps: 邻域半径阈值 (None为自动计算)
        min_samples: 核心点最小邻居数
        spatial_weight: 欧式距离权重 (默认0.6)
        temporal_weight: 时间相似性权重 (默认0.4)
        verbose: 是否打印调试信息

    Returns:
        clusters: dict {cluster_id: [customer_ids]}
        noise: list of noise points [customer_ids]
    """
    n_samples = len(customer_ids)

    if n_samples == 0:
        return {}, []

    # 计算所有对之间的混合距离
    if verbose:
        print("    Computing hybrid distance matrix...")

    hybrid_distances = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            dist = calculate_hybrid_distance(
                customer_ids[i], customer_ids[j],
                coordinates, data,
                spatial_weight=spatial_weight,
                temporal_weight=temporal_weight
            )
            hybrid_distances[i, j] = dist
            hybrid_distances[j, i] = dist

    # 自动计算eps（如果未指定）
    if eps is None:
        nearest_distances = []
        for i in range(n_samples):
            dists = hybrid_distances[i, hybrid_distances[i] > 0]
            if len(dists) > 0:
                min_dist = np.min(dists)
            else:
                min_dist = 0.5
            nearest_distances.append(min_dist)

        eps = np.mean(nearest_distances) * 1.5

        if verbose:
            print(f"    [DIAGNOSTIC INFO]")
            print(f"      Sample size: {n_samples}")
            print(f"      Min nearest distance: {np.min(nearest_distances):.6f}")
            print(f"      Max nearest distance: {np.max(nearest_distances):.6f}")
            print(f"      Mean nearest distance: {np.mean(nearest_distances):.6f}")
            print(f"      Auto-calculated eps: {eps:.6f}")
    else:
        if verbose:
            print(f"    Using provided eps: {eps:.6f}")

    # DBSCAN主循环 - 使用改进的实现
    labels = np.full(n_samples, -1, dtype=int)
    cluster_id = 0

    def range_query(point_idx):
        """查找邻域内的所有点"""
        neighbors = []
        for i in range(n_samples):
            if hybrid_distances[point_idx, i] <= eps:
                neighbors.append(i)
        return neighbors

    def expand_cluster(point_idx, neighbors, cluster_id):
        """扩展聚簇"""
        labels[point_idx] = cluster_id

        # 使用队列而不是递归以避免深度问题
        queue = list(neighbors)
        processed = set([point_idx])

        while queue:
            current_idx = queue.pop(0)

            if current_idx in processed:
                continue

            processed.add(current_idx)

            if labels[current_idx] == -2:
                labels[current_idx] = cluster_id
            elif labels[current_idx] == -1:
                labels[current_idx] = cluster_id
                current_neighbors = range_query(current_idx)

                if len(current_neighbors) >= min_samples:
                    for neighbor in current_neighbors:
                        if neighbor not in processed:
                            queue.append(neighbor)

    # 主DBSCAN循环
    for point_idx in range(n_samples):
        if labels[point_idx] != -1:
            continue

        neighbors = range_query(point_idx)

        if verbose and point_idx == 0:
            print(f"    [FIRST POINT ANALYSIS]")
            print(f"      Point 0 neighbors count: {len(neighbors)}")
            print(f"      Min samples threshold: {min_samples}")
            print(f"      Is core point: {len(neighbors) >= min_samples}")

        if len(neighbors) < min_samples:
            labels[point_idx] = -2
        else:
            expand_cluster(point_idx, neighbors, cluster_id)
            cluster_id += 1

    # 转换为字典格式
    clusters = {}
    noise = []

    for k in range(cluster_id):
        cluster_customers = [customer_ids[i] for i in range(n_samples)
                             if labels[i] == k]
        if cluster_customers:
            clusters[k] = cluster_customers

    noise = [customer_ids[i] for i in range(n_samples) if labels[i] == -2]

    if verbose:
        print(f"    [CLUSTERING RESULTS]")
        print(f"      eps used: {eps:.6f}")
        print(f"      Clusters found: {len(clusters)}")
        print(f"      Noise points: {len(noise)}")
        print(f"      Total labeled: {sum(len(c) for c in clusters.values())}")
        for cid, members in clusters.items():
            print(f"        Cluster {cid}: {len(members)} customers")

    return clusters, noise


def adjust_eps_for_subclustering(customer_ids, coordinates, data,
                                 spatial_weight=0.6, temporal_weight=0.4,
                                 target_clusters=3, max_attempts=5):
    """
    自适应调整eps，以获得期望数量的子聚簇

    Parameters:
        customer_ids: 客户ID列表
        coordinates: 坐标字典
        data: 问题数据
        spatial_weight: 空间权重
        temporal_weight: 时间权重
        target_clusters: 目标聚簇数量（约数）
        max_attempts: 最大尝试次数

    Returns:
        optimal_eps: 优化后的eps值
        clusters: 聚簇结果
        noise: 噪声点
    """
    n_samples = len(customer_ids)

    if n_samples < 4:
        return None, {0: customer_ids}, []

    print("      [EPS OPTIMIZATION] Computing distance matrix...")

    # 计算距离矩阵
    hybrid_distances = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            dist = calculate_hybrid_distance(
                customer_ids[i], customer_ids[j],
                coordinates, data,
                spatial_weight=spatial_weight,
                temporal_weight=temporal_weight
            )
            hybrid_distances[i, j] = dist
            hybrid_distances[j, i] = dist

    # 获取所有非零距离用于分析
    flat_distances = hybrid_distances[np.triu_indices_from(hybrid_distances, k=1)]
    flat_distances = flat_distances[flat_distances > 0]

    if len(flat_distances) == 0:
        print("      [WARNING] All distances are zero!")
        return None, {0: customer_ids}, []

    # 计算百分位数候选eps值
    percentiles = [40, 50, 60, 70, 80]  # 40th, 50th, 60th, 70th, 80th 百分位
    eps_candidates = np.percentile(flat_distances, percentiles)

    print(f"      Distance statistics:")
    print(f"        Min: {np.min(flat_distances):.6f}")
    print(f"        Max: {np.max(flat_distances):.6f}")
    print(f"        Mean: {np.mean(flat_distances):.6f}")
    print(f"        Median: {np.median(flat_distances):.6f}")
    print(f"      Testing {len(eps_candidates)} eps candidates...")

    best_eps = None
    best_cluster_count = 1
    min_diff = float('inf')
    results_log = []

    # ===== 改进的快速DBSCAN测试 =====
    for eps in eps_candidates:
        labels = np.full(n_samples, -1, dtype=int)
        cluster_id = 0

        # 使用与真实DBSCAN相同的逻辑
        for i in range(n_samples):
            if labels[i] != -1:
                continue

            # 范围查询：找到邻域内所有点
            neighbors = []
            for j in range(n_samples):
                if hybrid_distances[i, j] <= eps:
                    neighbors.append(j)

            # 检查是否为核心点
            if len(neighbors) >= 2:  # min_samples=2
                # 扩展聚簇
                labels[i] = cluster_id

                # BFS扩展
                queue = list(neighbors)
                processed = set([i])

                while queue:
                    current_idx = queue.pop(0)

                    if current_idx in processed:
                        continue
                    processed.add(current_idx)

                    if labels[current_idx] == -2:
                        labels[current_idx] = cluster_id
                    elif labels[current_idx] == -1:
                        labels[current_idx] = cluster_id

                        # 如果是核心点，继续扩展
                        current_neighbors = []
                        for k in range(n_samples):
                            if hybrid_distances[current_idx, k] <= eps:
                                current_neighbors.append(k)

                        if len(current_neighbors) >= 2:
                            for neighbor in current_neighbors:
                                if neighbor not in processed:
                                    queue.append(neighbor)

                cluster_id += 1
            else:
                labels[i] = -2  # 噪声点

        # 统计聚簇数
        cluster_count = len(set(l for l in labels if l >= 0))
        noise_count = sum(1 for l in labels if l == -2)

        diff = abs(cluster_count - target_clusters)
        results_log.append((eps, cluster_count, noise_count, diff))

        print(f"        eps={eps:.6f} → {cluster_count} clusters, {noise_count} noise (diff={diff})")

        if diff < min_diff:
            min_diff = diff
            best_eps = eps
            best_cluster_count = cluster_count

    print(f"      [RESULT] Best eps={best_eps:.6f} produces {best_cluster_count} clusters")

    # ===== 使用最佳eps进行最终聚簇 =====
    if best_eps:
        print(f"      [FINAL] Running dbscan_clustering_hybrid with eps={best_eps:.6f}...")
        clusters, noise = dbscan_clustering_hybrid(
            customer_ids, coordinates, data,
            eps=best_eps, min_samples=2,
            spatial_weight=spatial_weight,
            temporal_weight=temporal_weight,
            verbose=True  # 启用详细输出以验证结果
        )

        # 验证结果是否匹配
        actual_cluster_count = len(clusters)
        print(f"      [VERIFICATION] Expected: {best_cluster_count}, Actual: {actual_cluster_count}")

        if actual_cluster_count != best_cluster_count:
            print(f"      [WARNING] Cluster count mismatch!")
            print(f"        This may indicate eps was not properly applied in dbscan_clustering_hybrid")

        return best_eps, clusters, noise
    else:
        print(f"      [ERROR] No valid eps found!")
        return None, {0: customer_ids}, []


def dbscan_clustering(customer_ids, coordinates, eps=None, min_samples=2):
    """
    原始DBSCAN实现（保持向后兼容）

    Parameters:
        customer_ids: list of customer IDs
        coordinates: list of coordinates [(x, y), ...]
        eps: neighborhood radius (None for auto-calculation)
        min_samples: minimum neighbors for core points

    Returns:
        clusters: dict {cluster_id: [customer_ids]}
        noise: list of noise points [customer_ids]
    """
    n_samples = len(customer_ids)

    # Auto-calculate eps
    if eps is None:
        nearest_distances = []
        for i in range(n_samples):
            min_dist = float('inf')
            for j in range(n_samples):
                if i != j:
                    dist = euclidean_distance(coordinates[i], coordinates[j])
                    if dist < min_dist:
                        min_dist = dist
            nearest_distances.append(min_dist)

        eps = np.mean(nearest_distances) * 1.5
        print(f"    Auto-calculated eps: {eps:.2f} (avg nearest dist: {np.mean(nearest_distances):.2f})")

    # Initialize labels
    labels = np.full(n_samples, -1, dtype=int)
    cluster_id = 0

    def range_query(point_idx):
        """Find all points in eps neighborhood"""
        neighbors = []
        for i in range(n_samples):
            if euclidean_distance(coordinates[point_idx], coordinates[i]) <= eps:
                neighbors.append(i)
        return neighbors

    def expand_cluster(point_idx, neighbors, cluster_id):
        """Expand cluster"""
        labels[point_idx] = cluster_id

        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]

            if labels[neighbor_idx] == -2:
                labels[neighbor_idx] = cluster_id

            elif labels[neighbor_idx] == -1:
                labels[neighbor_idx] = cluster_id
                neighbor_neighbors = range_query(neighbor_idx)

                if len(neighbor_neighbors) >= min_samples:
                    neighbors.extend([n for n in neighbor_neighbors if n not in neighbors])

            i += 1

    # Main DBSCAN loop
    for point_idx in range(n_samples):
        if labels[point_idx] != -1:
            continue

        neighbors = range_query(point_idx)

        if len(neighbors) < min_samples:
            labels[point_idx] = -2
        else:
            expand_cluster(point_idx, neighbors, cluster_id)
            cluster_id += 1

    # Convert to dict format
    clusters = {}
    noise = []

    for k in range(cluster_id):
        cluster_customers = [customer_ids[i] for i in range(n_samples)
                             if labels[i] == k]
        if cluster_customers:
            clusters[k] = cluster_customers

    noise = [customer_ids[i] for i in range(n_samples) if labels[i] == -2]

    return clusters, noise

# ==================== K-means++ clustering ====================

def kmeans_plus_plus_init(coordinates, n_clusters, rng):
    """
    K-means++ initialization algorithm

    Parameters:
        coordinates: coordinate list [(x, y), ...]
        n_clusters: number of clusters
        rng: random number generator

    Returns:
        centers_idx: initial cluster center indices
    """
    n_samples = len(coordinates)
    centers_idx = []

    # Randomly select first center
    first_center = rng.integers(0, n_samples)
    centers_idx.append(first_center)

    # Select remaining centers
    for _ in range(n_clusters - 1):
        distances = np.full(n_samples, np.inf)
        for i in range(n_samples):
            if i in centers_idx:
                distances[i] = 0
                continue
            min_dist = min(euclidean_distance(coordinates[i], coordinates[c])
                           for c in centers_idx)
            distances[i] = min_dist

        # Select next center based on distance probability
        distances_squared = distances ** 2
        probabilities = distances_squared / distances_squared.sum()
        next_center = rng.choice(n_samples, p=probabilities)
        centers_idx.append(next_center)

    return centers_idx


def kmeans_clustering(customer_ids, coordinates, n_clusters, max_iters=100, rng=None):
    """
    K-means++ clustering

    Parameters:
        customer_ids: list of customer IDs
        coordinates: list of coordinates [(x, y), ...]
        n_clusters: number of clusters
        max_iters: maximum iterations
        rng: random number generator

    Returns:
        clusters: dict {cluster_id: [customer_ids]}
    """
    if rng is None:
        rng = np.random.default_rng()

    n_samples = len(customer_ids)
    if n_clusters >= n_samples:
        return {i: [customer_ids[i]] for i in range(n_samples)}

    # K-means++ initialization
    center_indices = kmeans_plus_plus_init(coordinates, n_clusters, rng)
    centers = [coordinates[idx] for idx in center_indices]

    # Clustering iterations
    labels = np.zeros(n_samples, dtype=int)
    for iteration in range(max_iters):
        old_labels = labels.copy()
        for i in range(n_samples):
            distances = [euclidean_distance(coordinates[i], center)
                         for center in centers]
            labels[i] = np.argmin(distances)

        if np.all(labels == old_labels):
            break

        for k in range(n_clusters):
            cluster_points = [coordinates[i] for i in range(n_samples)
                              if labels[i] == k]
            if cluster_points:
                centers[k] = np.mean(cluster_points, axis=0)

    # Convert to dict format
    clusters = {}
    for k in range(n_clusters):
        cluster_customers = [customer_ids[i] for i in range(n_samples)
                             if labels[i] == k]
        if cluster_customers:
            clusters[k] = cluster_customers

    return clusters


# ==================== DBSCAN clustering ====================

def dbscan_clustering(customer_ids, coordinates, eps=None, min_samples=2):
    """
    DBSCAN density-based clustering

    Parameters:
        customer_ids: list of customer IDs
        coordinates: list of coordinates [(x, y), ...]
        eps: neighborhood radius (None for auto-calculation)
        min_samples: minimum neighbors for core points

    Returns:
        clusters: dict {cluster_id: [customer_ids]}
        noise: list of noise points [customer_ids]
    """
    n_samples = len(customer_ids)

    # Auto-calculate eps
    if eps is None:
        nearest_distances = []
        for i in range(n_samples):
            min_dist = float('inf')
            for j in range(n_samples):
                if i != j:
                    dist = euclidean_distance(coordinates[i], coordinates[j])
                    if dist < min_dist:
                        min_dist = dist
            nearest_distances.append(min_dist)

        eps = np.mean(nearest_distances) * 1.5
        print(f"    Auto-calculated eps: {eps:.2f} (avg nearest dist: {np.mean(nearest_distances):.2f})")

    # Initialize labels
    labels = np.full(n_samples, -1, dtype=int)
    cluster_id = 0

    def range_query(point_idx):
        """Find all points in eps neighborhood"""
        neighbors = []
        for i in range(n_samples):
            if euclidean_distance(coordinates[point_idx], coordinates[i]) <= eps:
                neighbors.append(i)
        return neighbors

    def expand_cluster(point_idx, neighbors, cluster_id):
        """Expand cluster"""
        labels[point_idx] = cluster_id

        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]

            if labels[neighbor_idx] == -2:
                labels[neighbor_idx] = cluster_id

            elif labels[neighbor_idx] == -1:
                labels[neighbor_idx] = cluster_id
                neighbor_neighbors = range_query(neighbor_idx)

                if len(neighbor_neighbors) >= min_samples:
                    neighbors.extend([n for n in neighbor_neighbors if n not in neighbors])

            i += 1

    # Main DBSCAN loop
    for point_idx in range(n_samples):
        if labels[point_idx] != -1:
            continue

        neighbors = range_query(point_idx)

        if len(neighbors) < min_samples:
            labels[point_idx] = -2
        else:
            expand_cluster(point_idx, neighbors, cluster_id)
            cluster_id += 1

    # Convert to dict format
    clusters = {}
    noise = []

    for k in range(cluster_id):
        cluster_customers = [customer_ids[i] for i in range(n_samples)
                             if labels[i] == k]
        if cluster_customers:
            clusters[k] = cluster_customers

    noise = [customer_ids[i] for i in range(n_samples) if labels[i] == -2]

    return clusters, noise


# ==================== Nearest neighbor for cluster ====================

def nearest_neighbor_for_cluster(cluster_customers, depot_coord, customer_coords,
                                 demands, capacity):
    """
    Generate routes for a cluster using nearest neighbor

    Parameters:
        cluster_customers: list of customer IDs in cluster
        depot_coord: depot coordinate
        customer_coords: dict of customer coordinates
        demands: dict of customer demands
        capacity: vehicle capacity

    Returns:
        routes: list of routes
    """
    routes = []
    unvisited = set(cluster_customers)

    while unvisited:
        route = []
        route_demand = 0
        current_coord = depot_coord

        while unvisited:
            nearest = None
            min_distance = float('inf')

            for customer in unvisited:
                dist = euclidean_distance(current_coord, customer_coords[customer])
                if dist < min_distance:
                    min_distance = dist
                    nearest = customer

            if nearest is None:
                break

            if route_demand + demands[nearest] > capacity:
                break

            route.append(nearest)
            unvisited.remove(nearest)
            route_demand += demands[nearest]
            current_coord = customer_coords[nearest]

        if route:
            routes.append(route)

    return routes


# ==================== Initial solution generation strategies ====================

def create_initial_solution_nearest_neighbor(data):
    """
    Strategy 1: Traditional nearest neighbor algorithm

    Algorithm flow:
    1. Start from depot
    2. Greedily select nearest unvisited customer
    3. Check capacity constraint
    4. Continue until all customers visited

    Parameters:
        data: problem data

    Returns:
        tuple: (CvrpState, None)
    """
    routes = []
    unvisited = set(range(1, data["dimension"]))

    while unvisited:
        route = [0]
        route_demand = 0

        while unvisited:
            current = route[-1]
            nearest = next(
                (nb for nb in neighbors_by_distance(current, data) if nb in unvisited),
                None
            )
            if not nearest:
                break

            if route_demand + data["demand"][nearest] > data["capacity"]:
                break

            route.append(nearest)
            unvisited.remove(nearest)
            route_demand += data["demand"][nearest]

        routes.append(route[1:])

    return CvrpState(routes, data), None


def create_initial_solution_kmeans_dbscan(data, n_clusters_stage1=None,
                                          dbscan_eps=None, dbscan_min_samples=2,
                                          seed=1234, use_hybrid_dbscan=False,
                                          spatial_weight=0.6, temporal_weight=0.4):
    """
    Strategy 2: Two-stage clustering with K-means++ and DBSCAN

    Parameters:
        data: problem data
        n_clusters_stage1: stage 1 K-means cluster count (default: sqrt(customers))
        dbscan_eps: DBSCAN neighborhood radius (None for auto-calculation)
        dbscan_min_samples: DBSCAN minimum sample count
        seed: random seed
        use_hybrid_dbscan: use spatial + temporal similarity (default: False)
        spatial_weight: weight for spatial (Euclidean) distance (default: 0.6)
        temporal_weight: weight for temporal (DTW) similarity (default: 0.4)

    Returns:
        tuple: (CvrpState, cluster_info)
    """
    rng = np.random.default_rng(seed)

    # Prepare data
    customer_ids = list(range(1, data["dimension"]))
    customer_coords = {i: data["node_coord"][i] for i in customer_ids}
    depot_coord = data["node_coord"][0]
    coordinates = [customer_coords[i] for i in customer_ids]

    # Determine cluster count
    n_customers = len(customer_ids)
    if n_clusters_stage1 is None:
        n_clusters_stage1 = max(2, int(np.sqrt(n_customers)))

    print(f"Stage 1 (K-means++): {n_clusters_stage1} clusters")

    # Stage 1: K-means++ clustering
    stage1_clusters = kmeans_clustering(customer_ids, coordinates,
                                        n_clusters_stage1, rng=rng)

    print(f"Stage 1 complete: {len(stage1_clusters)} clusters")
    for cluster_id, customers in stage1_clusters.items():
        print(f"  Cluster {cluster_id}: {len(customers)} customers")

    # Store clustering info
    cluster_info = {
        'stage1': stage1_clusters,
        'stage2': {},
        'noise': [],
        'dbscan_eps': dbscan_eps,
        'use_hybrid': use_hybrid_dbscan,
        'spatial_weight': spatial_weight,
        'temporal_weight': temporal_weight
    }

    # Stage 2: DBSCAN clustering
    print("\nStage 2 (DBSCAN):")

    # 检查是否可以使用混合DBSCAN
    has_time_windows = len(data.get("ready_time", {})) > 1
    actual_use_hybrid = use_hybrid_dbscan and has_time_windows

    if actual_use_hybrid:
        print("  Using Hybrid DBSCAN (spatial: {:.1f}%, temporal: {:.1f}%)".format(
            spatial_weight * 100, temporal_weight * 100))
    else:
        if use_hybrid_dbscan and not has_time_windows:
            print("  Note: Time windows not available, using standard DBSCAN")
        print("  Using Standard DBSCAN (Euclidean distance only)")

    all_stage2_clusters = {}
    all_noise_points = []

    for cluster_id, cluster_customers in stage1_clusters.items():
        cluster_size = len(cluster_customers)

        if cluster_size <= 3:
            print(f"  Cluster {cluster_id}: too small, treating as single sub-cluster ({cluster_size} customers)")
            all_stage2_clusters[(cluster_id, 0)] = cluster_customers
        else:
            print(f"  Cluster {cluster_id}: DBSCAN clustering ({cluster_size} customers)")
            cluster_coords = {c: customer_coords[c] for c in cluster_customers}

            # 选择使用混合或原始DBSCAN
            if actual_use_hybrid:
                # 使用自适应eps找到更多子聚簇
                target_clusters = max(2, min(8, cluster_size // 10))  # 改进目标计算

                print(f"    Target sub-clusters: {target_clusters}")

                optimal_eps, stage2_clusters, noise = adjust_eps_for_subclustering(
                    cluster_customers,
                    cluster_coords,
                    data,
                    spatial_weight=spatial_weight,
                    temporal_weight=temporal_weight,
                    target_clusters=target_clusters,
                    max_attempts=5
                )

                # ===== 验证结果 =====
                actual_cluster_count = len(stage2_clusters)
                print(f"    [VERIFICATION] Target: {target_clusters}, Actual: {actual_cluster_count}")

                # 将stage2_clusters添加到all_stage2_clusters
                for sub_id, customers in stage2_clusters.items():
                    all_stage2_clusters[(cluster_id, sub_id)] = customers

                if noise:
                    all_noise_points.extend(noise)
            else:
                stage2_clusters, noise = dbscan_clustering(
                    cluster_customers,
                    [customer_coords[c] for c in cluster_customers],
                    eps=dbscan_eps, min_samples=dbscan_min_samples
                )

                # 添加到all_stage2_clusters
                for sub_id, customers in stage2_clusters.items():
                    all_stage2_clusters[(cluster_id, sub_id)] = customers

                if noise:
                    all_noise_points.extend(noise)

            print(f"    → {len(stage2_clusters)} sub-clusters, {len(noise)} noise points")

    cluster_info['stage2'] = all_stage2_clusters
    cluster_info['noise'] = all_noise_points

    # Create initial routes
    all_routes = []
    for cluster_id, customers in all_stage2_clusters.items():
        stage1_id = cluster_id[0]
        # 计算Stage 1聚簇的中心作为局部depot
        stage1_center_coords = tuple(
            np.mean([customer_coords[c] for c in stage1_clusters[stage1_id]], axis=0)
        )
        routes = nearest_neighbor_for_cluster(
            customers, stage1_center_coords, customer_coords,
            data["demand"], data["capacity"]
        )
        all_routes.extend(routes)

    print(f"\nInitial solution generation complete:")
    print(f"  Total routes: {len(all_routes)}")
    print(f"  Total customers: {sum(len(route) for route in all_routes)}")
    print(
        f"  Clustering method: {'Hybrid DBSCAN (spatial+temporal)' if actual_use_hybrid else 'Standard DBSCAN (spatial only)'}")

    return CvrpState(all_routes, data=data), cluster_info


# ==================== Initial solution generator factory ====================

class InitialSolutionGenerator:
    """Factory class for initial solution generation"""

    @staticmethod
    def create(strategy='nearest_neighbor', **kwargs):
        """
        Create initial solution

        Parameters:
            strategy: generation strategy name
                - 'nearest_neighbor': traditional nearest neighbor
                - 'kmeans_dbscan': K-means++ + DBSCAN two-stage clustering
            **kwargs: strategy-specific parameters
                - data: problem data (required)
                - n_clusters_stage1: stage 1 cluster count
                - dbscan_eps: DBSCAN neighborhood radius
                - dbscan_min_samples: DBSCAN minimum sample count
                - seed: random seed
                - use_hybrid_dbscan: use spatial + temporal similarity (bool)
                - spatial_weight: weight for spatial distance (0.0-1.0)
                - temporal_weight: weight for temporal similarity (0.0-1.0)

        Returns:
            tuple: (CvrpState, cluster_info)
        """
        data = kwargs.get('data')
        if data is None:
            raise ValueError("'data' parameter required")

        if strategy == 'nearest_neighbor':
            return create_initial_solution_nearest_neighbor(data)

        elif strategy == 'kmeans_dbscan':
            return create_initial_solution_kmeans_dbscan(
                data,
                n_clusters_stage1=kwargs.get('n_clusters_stage1'),
                dbscan_eps=kwargs.get('dbscan_eps'),
                dbscan_min_samples=kwargs.get('dbscan_min_samples', 2),
                seed=kwargs.get('seed', 1234),
                use_hybrid_dbscan=kwargs.get('use_hybrid_dbscan', False),
                spatial_weight=kwargs.get('spatial_weight', 0.6),
                temporal_weight=kwargs.get('temporal_weight', 0.4)
            )

        else:
            raise ValueError(f"Unknown strategy: {strategy}")