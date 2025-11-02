import numpy as np

from examples.hyym_alns.config import DEGREE_OF_DESTRUCTION


def random_removal(state, rng, data):
    """随机移除客户"""
    destroyed = state.copy()
    customer_count = data["dimension"] - 1
    customers_to_remove = int(customer_count * DEGREE_OF_DESTRUCTION)

    # 获取所有已分配的客户（在路线中但不在unassigned中）
    assigned_customers = []
    for route in destroyed.routes:
        for customer in route:
            if customer not in destroyed.unassigned:
                assigned_customers.append(customer)

    # 如果没有已分配的客户，返回原状态
    if not assigned_customers:
        return destroyed

    # 确保移除数量不超过已分配客户数
    customers_to_remove = min(customers_to_remove, len(assigned_customers))

    # 从已分配的客户中随机选择
    for customer in rng.choice(assigned_customers, customers_to_remove, replace=False):
        destroyed.unassigned.append(customer)
        try:
            route = destroyed.find_route(customer)
            route.remove(customer)
        except ValueError:
            # 如果找不到该客户，从unassigned中移除并继续
            destroyed.unassigned.remove(customer)
            continue

    return destroyed.remove_empty_routes()


def string_removal(state, rng, data):
    """字符串移除（连续客户块移除）"""
    destroyed = state.copy()
    if not state.routes:
        return destroyed

    # 计算参数
    avg_route_size = int(np.mean([len(route) for route in state.routes])) if state.routes else 1
    max_string_size = max(MAX_STRING_SIZE, avg_route_size)
    max_string_removals = min(len(state.routes), MAX_STRING_REMOVALS)

    destroyed_routes = []
    # 随机选择中心客户 - 仅从已分配的客户中选择
    assigned_customers = [c for route in destroyed.routes for c in route
                          if c not in destroyed.unassigned]

    if not assigned_customers:
        return destroyed

    center = rng.choice(assigned_customers)

    # 基于邻居选择路径进行字符串移除
    for customer in neighbors(center, data):
        if len(destroyed_routes) >= max_string_removals:
            break
        if customer in destroyed.unassigned:
            continue
        if not destroyed.is_assigned(customer):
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


# 辅助函数
def neighbors(customer, data):
    """获取客户的邻居（按距离排序）"""
    locations = np.argsort(data["edge_weight"][customer])
    return locations[locations != 0]  # 排除depot


def remove_string(route, cust, max_size, rng):
    """从路径中移除连续客户块"""
    size = rng.integers(1, min(len(route), max_size) + 1)
    start = route.index(cust) - rng.integers(size)
    idcs = [idx % len(route) for idx in range(start, start + size)]

    # 倒序移除避免索引错乱
    removed = []
    for idx in sorted(idcs, reverse=True):
        removed.append(route.pop(idx))
    return removed