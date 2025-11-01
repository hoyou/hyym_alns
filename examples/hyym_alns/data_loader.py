from types import SimpleNamespace
import vrplib

def load_instance(instance_path):
    """加载VRP实例数据"""
    return vrplib.read_instance(instance_path)

def load_best_solution(solution_path):
    """加载最佳已知解"""
    return SimpleNamespace(**vrplib.read_solution(solution_path))

def get_customer_count(data):
    """获取客户数量（不含 depot）"""
    return data["dimension"] - 1