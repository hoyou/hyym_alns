import numpy as np
from config import DEGREE_OF_DESTRUCTION, MAX_STRING_REMOVALS, MAX_STRING_SIZE


def random_removal(state, rng, data):
    """随机移除客户"""
    destroyed = state.copy()
    customer_count = data["dimension"] - 1
    customers_to_remove = int(customer_count * DEGREE_OF_DESTRUCTION)

    # 随机选择要移除的客户
    for customer in rng.choice(range(1, data["dimension"]), customers_to_remove, replace=False):
        destroyed.unassigned.append(customer)
        route = destroyed.find_route(customer)
        route.remove(customer)

    return destroyed.remove_empty_routes()


def string_removal(state, rng, data):
    """字符串移除（连续客户块移除）"""
    destroyed = state.copy()
    if not state.routes:
        return destroyed

    # 计算参数
    avg_route_size = int(np.mean([len(route) for route in state.routes]))
    max_string_size = max(MAX_STRING_SIZE, avg_route_size)
    max_string_removals = min(len(state.routes), MAX_STRING_REMOVALS)

    destroyed_routes = []
    # 随机选择中心客户
    center = rng.integers(1, data["dimension"])

    # 基于邻居选择路径进行字符串移除
    for customer in neighbors(center, data):
        if len(destroyed_routes) >= max_string_removals:
            break
        if customer in destroyed.unassigned:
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