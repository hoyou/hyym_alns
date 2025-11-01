"""
ALNS算法运行模块
"""

from alns import ALNS
from alns.select import RouletteWheel
from alns.accept import RecordToRecordTravel
from alns.stop import MaxIterations
import numpy.random as rnd
import time

from initial_solution import InitialSolutionGenerator


def run_alns(data, destroy_ops, repair_ops, seed, num_iterations,
             use_kmeans_dbscan_init=True, n_clusters_stage1=None,
             dbscan_eps=None, dbscan_min_samples=2):
    """
    运行ALNS算法

    参数:
        data: 问题数据
        destroy_ops: 破坏算子列表
        repair_ops: 修复算子列表
        seed: 随机种子
        num_iterations: 迭代次数
        use_kmeans_dbscan_init: 是否使用K-means++/DBSCAN初始解
        n_clusters_stage1: 第一阶段聚类数量
        dbscan_eps: DBSCAN邻域半径
        dbscan_min_samples: DBSCAN最小样本数

    返回:
        result: ALNS优化结果
        initial_solution: 初始解
        init_time: 初始解生成时间
        iterate_time: 迭代时间
        cluster_info: 聚类信息
    """
    # 初始化ALNS
    alns = ALNS(rnd.default_rng(seed))
    for op in destroy_ops:
        alns.add_destroy_operator(op)
    for op in repair_ops:
        alns.add_repair_operator(op)

    # 初始解 - 计时
    init_start = time.time()

    if use_kmeans_dbscan_init:
        print("使用两阶段聚类算法生成初始解 (K-means++ + DBSCAN)...")
        initial_solution, cluster_info = InitialSolutionGenerator.create(
            strategy='kmeans_dbscan',
            data=data,
            n_clusters_stage1=n_clusters_stage1,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            seed=seed
        )
    else:
        print("使用传统最近邻算法生成初始解...")
        initial_solution, cluster_info = InitialSolutionGenerator.create(
            strategy='nearest_neighbor',
            data=data
        )

    init_time = time.time() - init_start

    print(f"初始解生成完成，耗时: {init_time:.4f}秒")
    print(f"初始解目标值: {initial_solution.objective():.2f}")

    # 配置选择和接受准则
    select = RouletteWheel([25, 5, 1, 0], 0.8, 1, 1)
    accept = RecordToRecordTravel.autofit(
        initial_solution.objective(),
        0.02,
        0,
        num_iterations
    )
    stop = MaxIterations(num_iterations)

    # 运行迭代 - 计时
    iterate_start = time.time()
    result = alns.iterate(initial_solution, select, accept, stop, data=data)
    iterate_time = time.time() - iterate_start

    return result, initial_solution, init_time, iterate_time, cluster_info