
import copy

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
        """计算目标函数值（总距离）- no parameters needed"""
        return sum(self.route_cost(route, self.data) for route in self.routes)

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

    @staticmethod
    def route_cost(route, data):
        """计算单条路径的成本"""
        distances = data["edge_weight"]
        tour = [0] + route + [0]  # 起点和终点为depot（0）
        return sum(distances[tour[idx]][tour[idx + 1]] for idx in range(len(tour) - 1))

    def remove_empty_routes(self):
        """移除空路径"""
        self.routes = [route for route in self.routes if route]
        return self