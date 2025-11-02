from types import SimpleNamespace
import vrplib
import numpy as np


def load_instance(instance_path):
    """加载VRP实例数据"""
    return vrplib.read_instance(instance_path)


def load_best_solution(solution_path):
    """加载最佳已知解"""
    return SimpleNamespace(**vrplib.read_solution(solution_path))


def get_customer_count(data):
    """获取客户数量（不含 depot）"""
    return data["dimension"] - 1


def add_time_windows(data, seed=None, ready_time_range=(0, 800),
                     due_date_buffer=100, service_time_range=(10, 30)):
    """
    为每个客户随机生成 READY_TIME 和 DUE_DATE

    不修改原始data，返回扩展后的新data对象

    Parameters:
        data: 原始vrplib读取的数据字典
        seed: 随机种子 (默认为None，每次随机)
        ready_time_range: READY_TIME的范围 (min, max)
        due_date_buffer: DUE_DATE相对于READY_TIME的缓冲时间范围
        service_time_range: 服务时间范围 (min, max)

    Returns:
        新的data字典，包含 ready_time, due_date, service_time 字段

    示例:
        data = load_instance("instance.vrp")
        data = add_time_windows(data, seed=42)  # 添加时间窗口
    """
    if seed is not None:
        np.random.seed(seed)

    dimension = data["dimension"]

    # 初始化时间相关的字段
    if "ready_time" not in data:
        data["ready_time"] = {}
    if "due_date" not in data:
        data["due_date"] = {}
    if "service_time" not in data:
        data["service_time"] = {}

    # Depot (index 0) 的时间窗口
    data["ready_time"][0] = 0
    data["due_date"][0] = max(ready_time_range) * 10  # 足够大的值
    data["service_time"][0] = 0

    # 为每个客户生成随机的时间窗口
    ready_time_min, ready_time_max = ready_time_range
    service_time_min, service_time_max = service_time_range

    for i in range(1, dimension):
        # 生成READY_TIME
        ready_time = np.random.uniform(ready_time_min, ready_time_max)
        data["ready_time"][i] = int(ready_time)

        # 生成SERVICE_TIME
        service_time = np.random.uniform(service_time_min, service_time_max)
        data["service_time"][i] = int(service_time)

        # 生成DUE_DATE
        # DUE_DATE = READY_TIME + SERVICE_TIME + 随机缓冲
        buffer = np.random.uniform(due_date_buffer, due_date_buffer * 2)
        due_date = ready_time + service_time + buffer
        data["due_date"][i] = int(due_date)

    return data


def get_time_window_info(data):
    """
    获取时间窗口的统计信息

    Returns:
        dict: 包含统计信息
    """
    if "ready_time" not in data or "due_date" not in data:
        return None

    ready_times = [data["ready_time"][i] for i in range(1, data["dimension"])]
    due_dates = [data["due_date"][i] for i in range(1, data["dimension"])]
    service_times = [data["service_time"].get(i, 0) for i in range(1, data["dimension"])]

    return {
        "ready_time_min": min(ready_times),
        "ready_time_max": max(ready_times),
        "ready_time_avg": np.mean(ready_times),
        "due_date_min": min(due_dates),
        "due_date_max": max(due_dates),
        "due_date_avg": np.mean(due_dates),
        "service_time_min": min(service_times),
        "service_time_max": max(service_times),
        "service_time_avg": np.mean(service_times),
    }