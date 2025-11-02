import time
import os
import sys
from config import *
from data_loader import load_instance, load_best_solution
from operators import random_removal, string_removal, greedy_repair
from visualization import plot_solution, plot_objectives, plot_clustering
from alns_runner import run_alns
from acceptance_criteria import get_acceptance_info


def main():
    # 创建输出文件夹
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"创建输出文件夹: {OUTPUT_DIR}")

    start_time = time.time()

    # 1. 加载数据
    print("=" * 60)
    print("开始加载数据...")
    sys.stdout.flush()
    data_start = time.time()
    data = load_instance(INSTANCE_PATH)

    # 根据配置决定是否加载最佳已知解
    bks = None
    use_bks = USE_BEST_KNOWN_SOLUTION
    if use_bks:
        try:
            bks = load_best_solution(SOLUTION_PATH)
            print(f"已加载最佳已知解,目标值: {bks.cost}")
        except Exception as e:
            print(f"警告: 无法加载最佳已知解 - {e}")
            print("将继续运行但不进行与BKS的比较")
            use_bks = False
    else:
        print("根据配置,跳过加载最佳已知解")

    data_time = time.time() - data_start
    print(f"数据加载完成,耗时: {data_time:.2f}秒")
    sys.stdout.flush()

    # 2. 可视化最佳已知解(如果启用)
    plot_time = 0
    if use_bks and PLOT_BEST_SOLUTION and bks is not None:
        print("\n" + "=" * 60)
        print("绘制最佳已知解...")
        sys.stdout.flush()
        plot_start = time.time()
        from cvrp_state import CvrpState
        best_state = CvrpState(bks.routes, data=data)
        plot_solution(best_state, data, "Best known solution",
                      save_path=SAVE_BEST_SOLUTION_PATH, show=False)
        plot_time = time.time() - plot_start
        print(f"最佳已知解绘制完成,耗时: {plot_time:.2f}秒")
        sys.stdout.flush()

    # 3. 选择算子(可灵活组合)
    destroy_operators = [random_removal, string_removal]
    repair_operators = [greedy_repair]

    # 4. 运行ALNS
    print("\n" + "=" * 60)
    init_method = "K-means++/DBSCAN聚类" if USE_KMEANS_DBSCAN_INIT else "传统最近邻"
    print(f"ALNS配置:")
    print(f"  迭代次数: {NUM_ITERATIONS}")
    print(f"  初始解方法: {init_method}")
    print(f"  接受准则: {ACCEPTANCE_CRITERION}")

    if USE_KMEANS_DBSCAN_INIT:
        stage1_info = f"{N_CLUSTERS_STAGE1}" if N_CLUSTERS_STAGE1 else "自动"
        dbscan_info = f"eps={DBSCAN_EPS}" if DBSCAN_EPS else "自动"
        print(f"  聚类配置:")
        print(f"    - 第一阶段(K-means++): {stage1_info}")
        print(f"    - 第二阶段(DBSCAN): {dbscan_info}, min_samples={DBSCAN_MIN_SAMPLES}")
    sys.stdout.flush()

    alns_start = time.time()

    # 获取接受准则参数
    accept_params = ACCEPTANCE_PARAMS.get(ACCEPTANCE_CRITERION, {})

    result, initial_solution, init_time, iterate_time, cluster_info = run_alns(
        data,
        destroy_operators,
        repair_operators,
        SEED,
        NUM_ITERATIONS,
        use_kmeans_dbscan_init=USE_KMEANS_DBSCAN_INIT,
        n_clusters_stage1=N_CLUSTERS_STAGE1,
        dbscan_eps=DBSCAN_EPS,
        dbscan_min_samples=DBSCAN_MIN_SAMPLES,
        acceptance_criterion=ACCEPTANCE_CRITERION,
        acceptance_params=accept_params
    )
    alns_time = time.time() - alns_start

    print(f"\nALNS算法运行完成,总耗时: {alns_time:.2f}秒")
    print(f"  - 初始解生成耗时: {init_time:.4f}秒")
    print(f"  - ALNS迭代耗时: {iterate_time:.2f}秒")
    sys.stdout.flush()

    # 5. 结果分析
    print("\n" + "=" * 60)
    print("结果分析:")
    best_solution = result.best_state
    initial_obj = initial_solution.objective()
    best_obj = best_solution.objective()
    improvement = 100 * (initial_obj - best_obj) / initial_obj

    print(f"  初始解目标值: {initial_obj:.2f}")
    print(f"  最佳启发式解目标值: {best_obj:.2f}")
    print(f"  改进率: {improvement:.2f}%")

    if use_bks and bks is not None:
        pct_diff = 100 * (best_obj - bks.cost) / bks.cost
        initial_diff = 100 * (initial_obj - bks.cost) / bks.cost
        print(f"  初始解与最优解差距: {initial_diff:.2f}%")
        print(f"  最终解与最优解差距: {pct_diff:.2f}% (最优解: {bks.cost})")
    else:
        print(f"  (未提供最佳已知解,无法计算差距)")
    sys.stdout.flush()

    # 6. 可视化结果
    print("\n" + "=" * 60)
    print("绘制结果图表...")
    sys.stdout.flush()
    viz_start = time.time()

    # 6.1 绘制聚类结果(如果使用聚类)
    if USE_KMEANS_DBSCAN_INIT and cluster_info:
        cluster_path = f"{OUTPUT_DIR}/clustering_visualization.png"
        plot_clustering(data, cluster_info, save_path=cluster_path, show=False)

    # 6.2 绘制初始解
    if PLOT_INITIAL_SOLUTION:
        init_title = f"Initial solution ({'K-means++/DBSCAN' if USE_KMEANS_DBSCAN_INIT else 'Nearest Neighbor'})"
        plot_solution(initial_solution, data, init_title,
                      save_path=SAVE_INITIAL_SOLUTION_PATH, show=False)

    # 6.3 绘制目标函数曲线
    plot_objectives(result, save_path=SAVE_OBJECTIVES_PATH, show=False)

    # 6.4 绘制最终解
    plot_solution(best_solution, data, "ALNS optimized solution",
                  save_path=SAVE_FINAL_SOLUTION_PATH, show=False)

    viz_time = time.time() - viz_start
    print(f"结果图表绘制完成,耗时: {viz_time:.2f}秒")
    sys.stdout.flush()

    # 总耗时统计
    total_time = time.time() - start_time
    avg_iteration_time = iterate_time / NUM_ITERATIONS if NUM_ITERATIONS > 0 else 0

    print("\n" + "=" * 60)
    print("=" * 60)
    print("耗时统计详细汇总:")
    print("=" * 60)
    print(f"数据加载: {data_time:.4f}秒 ({100 * data_time / total_time:.2f}%)")

    if use_bks and PLOT_BEST_SOLUTION and bks is not None:
        print(f"最佳解绘制: {plot_time:.4f}秒 ({100 * plot_time / total_time:.2f}%)")

    print(f"\nALNS算法: {alns_time:.4f}秒 ({100 * alns_time / total_time:.2f}%)")
    print(f"  ├─ 初始解生成: {init_time:.4f}秒")
    print(f"  └─ ALNS迭代: {iterate_time:.4f}秒")
    print(f"      ├─ 迭代次数: {NUM_ITERATIONS}")
    print(f"      ├─ 平均/次: {avg_iteration_time * 1000:.4f}ms")
    print(f"      └─ 速率: {NUM_ITERATIONS / iterate_time:.2f}次/秒")

    print(f"\n结果可视化: {viz_time:.4f}秒 ({100 * viz_time / total_time:.2f}%)")
    print(f"\n总耗时: {total_time:.4f}秒")
    print("=" * 60)
    print(f"\n所有图片已保存至文件夹: {OUTPUT_DIR}/")
    sys.stdout.flush()


if __name__ == "__main__":
    # 可选: 显示接受准则帮助信息
    # if len(sys.argv) > 1 and sys.argv[1] == '--help-accept':
    #     print(get_acceptance_info())
    #     sys.exit(0)

    main()