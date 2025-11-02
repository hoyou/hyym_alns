"""
ALNS Operators for CVRPTW (Capacitated Vehicle Routing Problem with Time Windows)

Destroy Operators:
- random_removal: 随机移除
- string_removal: 字符串移除
- time_window_violation_removal: 时间窗口冲突移除
- demand_based_removal: 需求基础移除
- cluster_based_removal: 聚簇移除
- mixed_removal: 混合移除

Repair Operators:
- greedy_repair: 贪心修复
- time_window_aware_repair: 时间窗口感知修复
- demand_driven_repair: 需求驱动修复
- hybrid_repair: 混合修复
- sequential_repair: 顺序修复
"""

from .destroy import (
    random_removal,
    string_removal,
    time_window_violation_removal,
    demand_based_removal,
    cluster_based_removal,
    mixed_removal
)

from .repair import (
    greedy_repair,
    time_window_aware_repair,
    demand_driven_repair,
    hybrid_repair,
    sequential_repair
)

__all__ = [
    # Destroy operators
    'random_removal',
    'string_removal',
    'time_window_violation_removal',
    'demand_based_removal',
    'cluster_based_removal',
    'mixed_removal',

    # Repair operators
    'greedy_repair',
    'time_window_aware_repair',
    'demand_driven_repair',
    'hybrid_repair',
    'sequential_repair',
]