"""
Enhanced ALNS Repair Operators
Designed for CVRPTW (Capacitated Vehicle Routing Problem with Time Windows)
Incorporates:
- Time window constraints (ready_time, due_date, service_time)
- Demand/capacity constraints
- Multiple insertion heuristics with varying quality/speed tradeoffs
"""

import numpy as np


def euclidean_distance(coord1, coord2):
    """Calculate Euclidean distance between two coordinates"""
    return np.sqrt((coord1[0] - coord2[0]) ** 2 + (coord1[1] - coord2[1]) ** 2)


# ============================================================================
# 基础修复算子 (Original Operator)
# ============================================================================

def greedy_repair(state, rng, data):
    """
    贪婪修复：将未分配客户按随机顺序插入最优位置

    特点：
    - 快速但质量一般
    - 平衡多样性和可行性
    """
    repaired = state.copy()
    rng.shuffle(repaired.unassigned)

    while repaired.unassigned:
        customer = repaired.unassigned.pop()
        route, idx = best_insert_position(customer, repaired, data)
        if route is not None:
            route.insert(idx, customer)
        else:
            # 无法插入现有路径，创建新路径
            repaired.routes.append([customer])

    return repaired


# ============================================================================
# 时间窗口感知的修复算子
# ============================================================================

def time_window_aware_repair(state, rng, data):
    """
    时间窗口感知修复

    优先级：
    1. 按time window的严格程度排序（窗口越窄越优先）
    2. 为每个客户寻找可行的插入位置
    3. 如果无可行位置，则创建新路由或延迟处理

    Parameters:
        state: 破坏的状态
        rng: 随机数生成器
        data: 问题数据

    Returns:
        repaired: 修复后的状态
    """
    repaired = state.copy()

    # 按时间窗口宽度排序（窄窗口优先）
    unassigned_with_priority = []
    for customer in repaired.unassigned:
        ready_time = data.get("ready_time", {}).get(customer, 0)
        due_date = data.get("due_date", {}).get(customer, 10000)
        window_width = due_date - ready_time

        # 优先级：窗口越窄，优先级越高（分数越小）
        priority = window_width
        unassigned_with_priority.append((priority, customer))

    # 按窗口宽度排序，窄窗口优先
    unassigned_with_priority.sort(key=lambda x: x[0])

    remaining_unassigned = []

    for _, customer in unassigned_with_priority:
        route, idx = best_time_window_insert_position(customer, repaired, data)

        if route is not None:
            route.insert(idx, customer)
        else:
            # 无法插入，保留待处理
            remaining_unassigned.append(customer)

    repaired.unassigned = remaining_unassigned

    # 对无法插入的客户，创建新路由
    for customer in remaining_unassigned:
        repaired.routes.append([customer])
        repaired.unassigned.remove(customer)

    return repaired


def demand_driven_repair(state, rng, data):
    """
    需求驱动修复

    策略：
    1. 按需求从大到小排序（大需求优先）
    2. 为每个客户寻找容量充足的路由
    3. 优先在容量充足但利用率最高的路由中插入

    Parameters:
        state: 破坏的状态
        rng: 随机数生成器
        data: 问题数据

    Returns:
        repaired: 修复后的状态
    """
    repaired = state.copy()
    capacity = data["capacity"]

    # 按需求从大到小排序
    unassigned_sorted = sorted(repaired.unassigned,
                               key=lambda c: data["demand"][c],
                               reverse=True)

    remaining_unassigned = []

    for customer in unassigned_sorted:
        demand = data["demand"][customer]

        # 找到能容纳该客户的路由中成本增加最小的位置
        best_cost = float('inf')
        best_route = None
        best_idx = None

        for route in repaired.routes:
            # 检查容量
            route_demand = sum(data["demand"][c] for c in route)
            if route_demand + demand > capacity:
                continue

            # 检查时间可行性并计算插入成本
            for idx in range(len(route) + 1):
                if is_time_feasible(customer, route, idx, data):
                    cost = insertion_cost(customer, route, idx, data)
                    if cost < best_cost:
                        best_cost = cost
                        best_route = route
                        best_idx = idx

        if best_route is not None:
            best_route.insert(best_idx, customer)
        else:
            remaining_unassigned.append(customer)

    # 创建新路由处理无法插入的客户
    for customer in remaining_unassigned:
        repaired.routes.append([customer])

    repaired.unassigned = []
    return repaired


def hybrid_repair(state, rng, data):
    """
    混合修复算子

    结合多个修复策略：
    - 50% 时间窗口感知
    - 30% 需求驱动
    - 20% 贪心

    Parameters:
        state: 破坏的状态
        rng: 随机数生成器
        data: 问题数据

    Returns:
        repaired: 修复后的状态
    """
    strategy = rng.choice(['time_window', 'demand', 'greedy'],
                          p=[0.50, 0.30, 0.20])

    if strategy == 'time_window':
        return time_window_aware_repair(state, rng, data)
    elif strategy == 'demand':
        return demand_driven_repair(state, rng, data)
    else:  # greedy
        return greedy_repair(state, rng, data)


def sequential_repair(state, rng, data):
    """
    顺序修复算子

    使用多阶段方法：
    1. 第一阶段：尝试时间窗口感知修复
    2. 第二阶段：对剩余客户使用需求驱动修复
    3. 第三阶段：对还有剩余的客户使用贪心修复

    Parameters:
        state: 破坏的状态
        rng: 随机数生成器
        data: 问题数据

    Returns:
        repaired: 修复后的状态
    """
    # 阶段1：时间窗口感知
    repaired = state.copy()

    unassigned_with_priority = []
    for customer in repaired.unassigned:
        ready_time = data.get("ready_time", {}).get(customer, 0)
        due_date = data.get("due_date", {}).get(customer, 10000)
        window_width = due_date - ready_time
        priority = window_width
        unassigned_with_priority.append((priority, customer))

    unassigned_with_priority.sort(key=lambda x: x[0])

    stage1_unassigned = []
    for _, customer in unassigned_with_priority:
        route, idx = best_time_window_insert_position(customer, repaired, data)
        if route is not None:
            route.insert(idx, customer)
        else:
            stage1_unassigned.append(customer)

    repaired.unassigned = stage1_unassigned

    # 阶段2：需求驱动
    capacity = data["capacity"]
    unassigned_sorted = sorted(repaired.unassigned,
                               key=lambda c: data["demand"][c],
                               reverse=True)

    stage2_unassigned = []
    for customer in unassigned_sorted:
        demand = data["demand"][customer]

        best_cost = float('inf')
        best_route = None
        best_idx = None

        for route in repaired.routes:
            route_demand = sum(data["demand"][c] for c in route)
            if route_demand + demand > capacity:
                continue

            for idx in range(len(route) + 1):
                if is_time_feasible(customer, route, idx, data):
                    cost = insertion_cost(customer, route, idx, data)
                    if cost < best_cost:
                        best_cost = cost
                        best_route = route
                        best_idx = idx

        if best_route is not None:
            best_route.insert(best_idx, customer)
        else:
            stage2_unassigned.append(customer)

    repaired.unassigned = stage2_unassigned

    # 阶段3：贪心修复
    rng.shuffle(repaired.unassigned)

    while repaired.unassigned:
        customer = repaired.unassigned.pop()
        route, idx = best_insert_position(customer, repaired, data)
        if route is not None:
            route.insert(idx, customer)
        else:
            repaired.routes.append([customer])

    return repaired


# ============================================================================
# 辅助函数
# ============================================================================

def best_insert_position(customer, state, data):
    """
    找到客户的最优插入位置（基于成本增加最小）
    """
    best_cost = float('inf')
    best_route = None
    best_idx = None

    for route in state.routes:
        # 检查容量约束
        route_demand = sum(data["demand"][c] for c in route)
        if route_demand + data["demand"][customer] > data["capacity"]:
            continue

        # 找最优插入位置
        for idx in range(len(route) + 1):
            cost = insertion_cost(customer, route, idx, data)
            if cost < best_cost:
                best_cost = cost
                best_route = route
                best_idx = idx

    return best_route, best_idx


def best_time_window_insert_position(customer, state, data):
    """
    找到满足时间窗口约束的最优插入位置

    优先级：
    1. 首先检查时间可行性
    2. 在可行位置中选择成本最小的
    3. 如果没有可行位置，返回None
    """
    best_cost = float('inf')
    best_route = None
    best_idx = None

    for route in state.routes:
        # 检查容量约束
        route_demand = sum(data["demand"][c] for c in route)
        if route_demand + data["demand"][customer] > data["capacity"]:
            continue

        # 检查每个可能的插入位置
        for idx in range(len(route) + 1):
            # 首先检查时间可行性
            if not is_time_feasible(customer, route, idx, data):
                continue

            # 如果时间可行，计算成本
            cost = insertion_cost(customer, route, idx, data)
            if cost < best_cost:
                best_cost = cost
                best_route = route
                best_idx = idx

    return best_route, best_idx


def is_time_feasible(customer, route, idx, data):
    """
    检查在指定位置插入客户是否满足时间窗口约束

    Parameters:
        customer: 待插入客户ID
        route: 目标路由
        idx: 插入位置（0到len(route)）
        data: 问题数据

    Returns:
        feasible: 是否可行
    """
    depot_coord = data["node_coord"][0]
    customer_coord = data["node_coord"][customer]
    customer_ready = data.get("ready_time", {}).get(customer, 0)
    customer_due = data.get("due_date", {}).get(customer, 10000)
    customer_service = data.get("service_time", {}).get(customer, 0)

    # 模拟插入后的时间可行性
    current_time = 0

    # 遍历插入位置之前的客户
    for i in range(idx):
        cust = route[i]
        cust_coord = data["node_coord"][cust]
        cust_ready = data.get("ready_time", {}).get(cust, 0)
        cust_service = data.get("service_time", {}).get(cust, 0)

        if i == 0:
            travel_time = euclidean_distance(depot_coord, cust_coord) / 10.0
        else:
            prev_coord = data["node_coord"][route[i - 1]]
            travel_time = euclidean_distance(prev_coord, cust_coord) / 10.0

        arrival_time = max(current_time + travel_time, cust_ready)
        current_time = arrival_time + cust_service

    # 计算待插入客户的到达时间
    if idx == 0:
        travel_time = euclidean_distance(depot_coord, customer_coord) / 10.0
    else:
        prev_coord = data["node_coord"][route[idx - 1]]
        travel_time = euclidean_distance(prev_coord, customer_coord) / 10.0

    arrival_time = current_time + travel_time

    # 检查时间窗口约束
    if arrival_time > customer_due:
        return False  # 太晚到达

    # 检查插入该客户后，后续客户是否仍可行
    updated_time = max(arrival_time, customer_ready) + customer_service

    for i in range(idx, len(route)):
        cust = route[i]
        cust_coord = data["node_coord"][cust]
        cust_ready = data.get("ready_time", {}).get(cust, 0)
        cust_due = data.get("due_date", {}).get(cust, 10000)
        cust_service = data.get("service_time", {}).get(cust, 0)

        if i == idx:
            travel_time = euclidean_distance(customer_coord, cust_coord) / 10.0
        else:
            prev_coord = data["node_coord"][route[i - 1]]
            travel_time = euclidean_distance(prev_coord, cust_coord) / 10.0

        arrival_time = updated_time + travel_time

        if arrival_time > cust_due:
            return False  # 后续客户无法满足

        updated_time = max(arrival_time, cust_ready) + cust_service

    return True


def insertion_cost(customer, route, idx, data):
    """
    计算在指定位置插入客户的成本增加

    成本计算：
    - 距离增加
    - 时间等待成本
    - 路由长度调整
    """
    dist = data["edge_weight"]
    depot_coord = data["node_coord"][0]
    customer_coord = data["node_coord"][customer]

    if idx == 0:
        pred = 0  # depot
        pred_coord = depot_coord
    else:
        pred = route[idx - 1]
        pred_coord = data["node_coord"][pred]

    if idx == len(route):
        succ = 0  # return to depot
        succ_coord = depot_coord
    else:
        succ = route[idx]
        succ_coord = data["node_coord"][succ]

    # 距离成本
    insertion_distance_cost = (euclidean_distance(pred_coord, customer_coord) +
                               euclidean_distance(customer_coord, succ_coord) -
                               euclidean_distance(pred_coord, succ_coord))

    # 时间成本（等待时间和服务时间）
    customer_ready = data.get("ready_time", {}).get(customer, 0)
    customer_service = data.get("service_time", {}).get(customer, 0)
    time_cost = customer_service  # 基础服务时间

    # 可选：如果在约束区间内，加入等待时间成本
    if customer_ready > 0:
        time_cost += max(0, customer_ready - (euclidean_distance(pred_coord, customer_coord) / 10.0))

    # 综合成本
    total_cost = insertion_distance_cost + time_cost * 0.1  # 时间权重较小

    return total_cost