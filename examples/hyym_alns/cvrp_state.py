import copy
import numpy as np


class CvrpState:
    def __init__(self, routes, data, unassigned=None):
        self.routes = routes  # 路径列表，每个路径为客户ID列表
        self.data = data  # Store data reference in the state
        self.unassigned = unassigned if unassigned is not None else []  # 未分配客户

    def copy(self):
        """复制当前状态"""
        return CvrpState(
            copy.deepcopy(self.routes),
            self.data,  # Share the data reference (no need to deep copy)
            self.unassigned.copy()
        )

    def objective(self):
        """
        计算目标函数值（总距离）

        如果存在时间窗口，则计算距离 + 时间罚函数
        """
        total_cost = 0

        for route in self.routes:
            route_cost = self.route_cost(route, self.data)
            total_cost += route_cost

        # 如果有时间窗口约束，添加时间罚函数
        if self._has_time_windows():
            time_penalty = self._calculate_time_window_penalty(self.routes)
            total_cost += time_penalty

        return total_cost

    @property
    def cost(self):
        """兼容原有cost属性"""
        return self.objective()

    def find_route(self, customer):
        """查找客户所在的路径"""
        for route in self.routes:
            if customer in route:
                return route
        raise ValueError(f"Customer {customer} not found in any route")

    def is_assigned(self, customer):
        """检查客户是否已分配到某条路线"""
        return any(customer in route for route in self.routes)

    def is_unassigned(self, customer):
        """检查客户是否在未分配列表中"""
        return customer in self.unassigned

    @staticmethod
    def route_cost(route, data):
        """计算单条路径的成本（仅距离）"""
        distances = data["edge_weight"]
        tour = [0] + route + [0]  # 起点和终点为depot（0）
        return sum(distances[tour[idx]][tour[idx + 1]] for idx in range(len(tour) - 1))

    @staticmethod
    def route_cost_with_time_window(route, data, start_time=0):
        """
        计算单条路径的成本，包括距离和时间窗口违反罚函数

        Parameters:
            route: 路径（不包括depot）
            data: 问题数据
            start_time: 出发时间（默认为0）

        Returns:
            (distance_cost, time_penalty, is_feasible)
        """
        distances = data["edge_weight"]
        ready_times = data.get("ready_time", {})
        due_dates = data.get("due_date", {})
        service_times = data.get("service_time", {})

        tour = [0] + route + [0]
        distance_cost = 0
        time_penalty = 0
        current_time = start_time
        is_feasible = True

        # 计算距离成本
        for idx in range(len(tour) - 1):
            from_node = tour[idx]
            to_node = tour[idx + 1]
            travel_time = distances[from_node][to_node]  # 假设距离 = 时间
            distance_cost += travel_time

            # 到达下一个节点的时间
            arrival_time = current_time + travel_time

            if to_node != 0:  # 不是depot
                # 检查时间窗口
                ready_time = ready_times.get(to_node, 0)
                due_date = due_dates.get(to_node, float('inf'))
                service_time = service_times.get(to_node, 0)

                # 如果到达时间早于READY_TIME，等待
                if arrival_time < ready_time:
                    arrival_time = ready_time

                # 计算时间违反罚函数
                if arrival_time > due_date:
                    time_penalty += 1000 * (arrival_time - due_date)  # 违反DUE_DATE的罚函数
                    is_feasible = False

                # 更新当前时间（服务 + 等待）
                current_time = arrival_time + service_time
            else:
                current_time = arrival_time

        return distance_cost, time_penalty, is_feasible

    def _has_time_windows(self):
        """检查是否存在时间窗口数据"""
        return ("ready_time" in self.data and
                "due_date" in self.data and
                len(self.data.get("ready_time", {})) > 1)

    def _calculate_time_window_penalty(self, routes, penalty_weight=1000.0):
        """
        计算时间窗口违反的总罚函数

        Parameters:
            routes: 所有路径
            penalty_weight: 违反时间窗口的单位罚函数

        Returns:
            总罚函数值
        """
        total_penalty = 0

        ready_times = self.data.get("ready_time", {})
        due_dates = self.data.get("due_date", {})
        service_times = self.data.get("service_time", {})
        distances = self.data.get("edge_weight", {})

        for route in routes:
            if not route:
                continue

            tour = [0] + route + [0]
            current_time = 0

            for idx in range(len(tour) - 1):
                from_node = tour[idx]
                to_node = tour[idx + 1]

                # 计算旅行时间
                travel_time = distances[from_node][to_node]
                arrival_time = current_time + travel_time

                if to_node != 0:  # 不是depot
                    ready_time = ready_times.get(to_node, 0)
                    due_date = due_dates.get(to_node, float('inf'))
                    service_time = service_times.get(to_node, 0)

                    # 早到则等待
                    if arrival_time < ready_time:
                        arrival_time = ready_time

                    # 晚到则计算罚函数
                    if arrival_time > due_date:
                        total_penalty += penalty_weight * (arrival_time - due_date)

                    current_time = arrival_time + service_time
                else:
                    current_time = arrival_time

        return total_penalty

    def remove_empty_routes(self):
        """移除空路径"""
        self.routes = [route for route in self.routes if route]
        return self