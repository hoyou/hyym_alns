"""
Enhanced ALNS Destroy Operators
Designed for CVRPTW (Capacitated Vehicle Routing Problem with Time Windows)
Incorporates:
- Time window constraints (ready_time, due_date, service_time)
- Demand/capacity constraints
- Multiple destruction strategies with varying intensities
"""

import numpy as np

from examples.hyym_alns.config import DEGREE_OF_DESTRUCTION


def euclidean_distance(coord1, coord2):
    """Calculate Euclidean distance between two coordinates"""
    return np.sqrt((coord1[0] - coord2[0]) ** 2 + (coord1[1] - coord2[1]) ** 2)


# ============================================================================
# 基础销毁算子 (Original Operators)
# ============================================================================

def random_removal(state, rng, data):
    """
    随机移除客户

    特点：
    - 完全随机选择移除对象
    - 不考虑任何约束或特征
    - 多样性高，扰动强度可控
    """
    destroyed = state.copy()
    customer_count = data["dimension"] - 1
    customers_to_remove = int(customer_count * DEGREE_OF_DESTRUCTION)

    # 获取所有已分配的客户
    assigned_customers = []
    for route in destroyed.routes:
        for customer in route:
            if customer not in destroyed.unassigned:
                assigned_customers.append(customer)

    if not assigned_customers:
        return destroyed

    customers_to_remove = min(customers_to_remove, len(assigned_customers))

    # 随机选择并移除
    for customer in rng.choice(assigned_customers, customers_to_remove, replace=False):
        destroyed.unassigned.append(customer)
        try:
            route = destroyed.find_route(customer)
            route.remove(customer)
        except ValueError:
            destroyed.unassigned.remove(customer)
            continue

    return destroyed.remove_empty_routes()


def string_removal(state, rng, data):
    """
    字符串移除（连续客户块）

    特点：
    - 移除路径中的连续客户块
    - 保持局部结构破坏
    - 有利于局部优化
    """
    destroyed = state.copy()
    if not state.routes:
        return destroyed

    MAX_STRING_SIZE = 6
    MAX_STRING_REMOVALS = 3

    avg_route_size = int(np.mean([len(route) for route in state.routes])) if state.routes else 1
    max_string_size = max(MAX_STRING_SIZE, avg_route_size)
    max_string_removals = min(len(state.routes), MAX_STRING_REMOVALS)

    destroyed_routes = []
    assigned_customers = [c for route in destroyed.routes for c in route
                          if c not in destroyed.unassigned]

    if not assigned_customers:
        return destroyed

    center = rng.choice(assigned_customers)

    # 获取中心客户的邻近客户
    for customer in neighbors(center, data):
        if len(destroyed_routes) >= max_string_removals:
            break
        if customer in destroyed.unassigned or not destroyed.is_assigned(customer):
            continue
        try:
            route = destroyed.find_route(customer)
        except ValueError:
            continue
        if route in destroyed_routes:
            continue

        # 移除连续客户块
        removed = remove_string(route, customer, max_string_size, rng)
        destroyed.unassigned.extend(removed)
        destroyed_routes.append(route)

    return destroyed.remove_empty_routes()


# ============================================================================
# 时间窗口感知的销毁算子
# ============================================================================

def time_window_violation_removal(state, rng, **kwargs):
    """
    基于时间窗口冲突的销毁算子

    优先移除：
    1. 违反时间窗口的客户
    2. 时间窗口紧张的客户序列
    3. 导致大量等待时间的客户

    Parameters:
        state: 当前解状态
        rng: 随机数生成器
        **kwargs: 包含 'data' 和可选的 'p_remove'
    """
    data = kwargs.get('data')
    if data is None:
        raise ValueError("time_window_violation_removal requires 'data' in kwargs")

    p_remove = kwargs.get('p_remove', 0.15)

    destroyed = state.copy()
    customer_count = data["dimension"] - 1
    customers_to_remove = max(1, int(customer_count * p_remove))

    # ... rest of the function remains the same ...
    time_violations = {}

    for route in destroyed.routes:
        current_time = 0

        for customer in route:
            if customer in destroyed.unassigned:
                continue

            ready_time = data.get("ready_time", {}).get(customer, 0)
            due_date = data.get("due_date", {}).get(customer, 10000)
            service_time = data.get("service_time", {}).get(customer, 0)

            customer_coord = data["node_coord"][customer]
            if len(route) > 0 and route.index(customer) > 0:
                prev_idx = route.index(customer) - 1
                prev_customer = route[prev_idx]
                prev_coord = data["node_coord"][prev_customer]
                travel_time = euclidean_distance(prev_coord, customer_coord) / 10.0
            else:
                depot_coord = data["node_coord"][0]
                travel_time = euclidean_distance(depot_coord, customer_coord) / 10.0

            arrival_time = current_time + travel_time

            window_width = max(1, due_date - ready_time)
            wait_time = max(0, ready_time - arrival_time)
            lateness = max(0, arrival_time - due_date)

            tightness_score = (lateness * 10 +
                               wait_time * 0.5 +
                               (1.0 / window_width) * 2)

            time_violations[customer] = tightness_score
            current_time = max(arrival_time, ready_time) + service_time

    if time_violations:
        sorted_customers = sorted(time_violations.items(),
                                  key=lambda x: x[1],
                                  reverse=True)
        customers_to_remove = min(customers_to_remove, len(sorted_customers))

        for customer, _ in sorted_customers[:customers_to_remove]:
            destroyed.unassigned.append(customer)
            try:
                route = destroyed.find_route(customer)
                route.remove(customer)
            except ValueError:
                destroyed.unassigned.remove(customer)
                continue

    return destroyed.remove_empty_routes()


def demand_based_removal(state, rng, **kwargs):
    """
    基于需求的销毁算子

    优先移除：
    1. 需求量大的客户（占用容量多）
    2. 导致容量瓶颈的客户簇
    3. 需求与路径负载不匹配的客户

    Parameters:
        state: 当前解状态
        rng: 随机数生成器
        **kwargs: 包含 'data' 和可选的 'intensity'
    """
    data = kwargs.get('data')
    if data is None:
        raise ValueError("demand_based_removal requires 'data' in kwargs")

    intensity = kwargs.get('intensity', 0.15)

    destroyed = state.copy()
    customer_count = data["dimension"] - 1
    customers_to_remove = max(1, int(customer_count * intensity))

    removal_priority = {}

    for route in destroyed.routes:
        route_demand = sum(data["demand"][c] for c in route)
        route_length = len(route)
        capacity = data["capacity"]

        for customer in route:
            if customer in destroyed.unassigned:
                continue

            demand = data["demand"][customer]
            demand_ratio = demand / capacity
            capacity_utilization = route_demand / capacity
            avg_demand = route_demand / max(1, route_length)
            relative_demand = demand / max(1, avg_demand)

            priority = (demand_ratio * 2 +
                        capacity_utilization * 1 +
                        relative_demand * 0.5)

            removal_priority[customer] = priority

    if removal_priority:
        sorted_customers = sorted(removal_priority.items(),
                                  key=lambda x: x[1],
                                  reverse=True)
        customers_to_remove = min(customers_to_remove, len(sorted_customers))

        for customer, _ in sorted_customers[:customers_to_remove]:
            destroyed.unassigned.append(customer)
            try:
                route = destroyed.find_route(customer)
                route.remove(customer)
            except ValueError:
                destroyed.unassigned.remove(customer)
                continue

    return destroyed.remove_empty_routes()


def cluster_based_removal(state, rng, **kwargs):
    """
    基于聚簇的销毁算子

    选择地理位置接近且时间窗口相似的客户群移除

    Parameters:
        state: 当前解状态
        rng: 随机数生成器
        **kwargs: 包含 'data' 和可选的 'cluster_size_range'
    """
    data = kwargs.get('data')
    if data is None:
        raise ValueError("cluster_based_removal requires 'data' in kwargs")

    cluster_size_range = kwargs.get('cluster_size_range', (2, 6))

    destroyed = state.copy()
    assigned_customers = [c for route in destroyed.routes for c in route
                          if c not in destroyed.unassigned]

    if len(assigned_customers) < cluster_size_range[0]:
        return random_removal(state, rng, **kwargs)

    seed_customer = rng.choice(assigned_customers)

    similarity_scores = {}
    for customer in assigned_customers:
        if customer == seed_customer:
            continue

        seed_coord = data["node_coord"][seed_customer]
        customer_coord = data["node_coord"][customer]
        geo_distance = euclidean_distance(seed_coord, customer_coord)

        seed_ready = data.get("ready_time", {}).get(seed_customer, 0)
        seed_due = data.get("due_date", {}).get(seed_customer, 10000)
        customer_ready = data.get("ready_time", {}).get(customer, 0)
        customer_due = data.get("due_date", {}).get(customer, 10000)

        time_distance = (abs(seed_ready - customer_ready) +
                         abs(seed_due - customer_due)) / 2.0

        similarity = 1.0 / (1.0 + geo_distance + time_distance / 100.0)
        similarity_scores[customer] = similarity

    cluster_size = rng.integers(cluster_size_range[0], cluster_size_range[1] + 1)
    if similarity_scores:
        sorted_customers = sorted(similarity_scores.items(),
                                  key=lambda x: x[1],
                                  reverse=True)
        cluster = [seed_customer] + [c for c, _ in sorted_customers[:cluster_size - 1]]

        for customer in cluster:
            destroyed.unassigned.append(customer)
            try:
                route = destroyed.find_route(customer)
                route.remove(customer)
            except ValueError:
                destroyed.unassigned.remove(customer)
                continue

    return destroyed.remove_empty_routes()


def mixed_removal(state, rng, **kwargs):
    """
    混合销毁算子

    随机组合多种销毁策略
    - 30% 随机移除
    - 30% 时间窗口冲突移除
    - 25% 需求基础移除
    - 15% 聚簇移除

    Parameters:
        state: 当前解状态
        rng: 随机数生成器
        **kwargs: 包含 'data'
    """
    strategy = rng.choice(['random', 'time_window', 'demand', 'cluster'],
                          p=[0.30, 0.30, 0.25, 0.15])

    if strategy == 'random':
        return random_removal(state, rng, **kwargs)
    elif strategy == 'time_window':
        return time_window_violation_removal(state, rng, **kwargs)
    elif strategy == 'demand':
        return demand_based_removal(state, rng, **kwargs)
    else:  # cluster
        return cluster_based_removal(state, rng, **kwargs)


# ============================================================================
# 辅助函数
# ============================================================================

def neighbors(customer, data):
    """获取客户的邻近客户（按距离排序）"""
    locations = np.argsort(data["edge_weight"][customer])
    return locations[locations != 0]


def remove_string(route, cust, max_size, rng):
    """从路径中移除连续客户块"""
    size = rng.integers(1, min(len(route), max_size) + 1)
    start = route.index(cust) - rng.integers(0, size)
    idcs = [idx % len(route) for idx in range(start, start + size)]

    removed = []
    for idx in sorted(idcs, reverse=True):
        removed.append(route.pop(idx))
    return removed