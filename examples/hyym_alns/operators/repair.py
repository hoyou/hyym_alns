def greedy_repair(state, rng, data):
    """贪婪修复：将未分配客户插入最优位置"""
    repaired = state.copy()
    rng.shuffle(repaired.unassigned)  # 随机打乱未分配客户顺序

    while repaired.unassigned:
        customer = repaired.unassigned.pop()
        route, idx = best_insert_position(customer, repaired, data)
        if route is not None:
            route.insert(idx, customer)
        else:
            # 无法插入现有路径，创建新路径
            repaired.routes.append([customer])

    return repaired


# 辅助函数
def best_insert_position(customer, state, data):
    """找到客户的最优插入位置（最小成本增量）"""
    best_cost = None
    best_route = None
    best_idx = None

    for route in state.routes:
        for idx in range(len(route) + 1):
            if can_insert(customer, route, data):
                cost = insert_cost(customer, route, idx, data)
                if best_cost is None or cost < best_cost:
                    best_cost, best_route, best_idx = cost, route, idx

    return best_route, best_idx


def can_insert(customer, route, data):
    """检查客户是否可插入路径（不超过容量）"""
    total_demand = data["demand"][route].sum() + data["demand"][customer]
    return total_demand <= data["capacity"]


def insert_cost(customer, route, idx, data):
    """计算插入客户的成本增量"""
    dist = data["edge_weight"]
    pred = 0 if idx == 0 else route[idx - 1]  # 前序节点（depot或路径中节点）
    succ = 0 if idx == len(route) else route[idx]  # 后序节点
    return dist[pred][customer] + dist[customer][succ] - dist[pred][succ]