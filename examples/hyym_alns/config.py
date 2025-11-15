
"""
Configuration file for two-stage ALNS routing optimization
"""

# Problem instance configuration
# INSTANCE_PATH = "../data/instances/XML100_1111_02.vrp"
INSTANCE_PATH = "../data/genData/XML3000_1111_02.vrp"
SOLUTION_PATH = "../data/solutions/XML100_1111_01.sol"

# Output configuration
OUTPUT_DIR = "output"
PLOT_INITIAL_SOLUTION = False
PLOT_BEST_SOLUTION = True

ENABLE_ALGORITHM_COMPARISON = True

# Save paths
SAVE_INITIAL_SOLUTION_PATH = f"{OUTPUT_DIR}/initial_solution.png"
SAVE_BEST_SOLUTION_PATH = f"{OUTPUT_DIR}/best_known_solution.png"
SAVE_FINAL_SOLUTION_PATH = f"{OUTPUT_DIR}/final_two_stage_alns_solution.png"
SAVE_OBJECTIVES_PATH = f"{OUTPUT_DIR}/stage1_optimization_progress.png"

# Use best known solution for comparison
USE_BEST_KNOWN_SOLUTION = True

# Initial solution generation configuration
USE_KMEANS_DBSCAN_INIT = True
N_CLUSTERS_STAGE1 = None  # Auto-calculate as sqrt(num_customers)
DBSCAN_EPS = None  # Auto-calculate
DBSCAN_MIN_SAMPLES = 2

# Two-stage ALNS configuration
SEED = 42

# Stage 1 ALNS iterations (inter-cluster routing)
NUM_ITERATIONS_STAGE1 = 50

# Stage 2 ALNS iterations per cluster (intra-cluster routing)
NUM_ITERATIONS_STAGE2 = 800




# ==================== 算法配置 ====================
SEED = 1234
NUM_ITERATIONS = 3000
DEGREE_OF_DESTRUCTION = 0.05  # 随机销毁比例

# ==================== 算子配置 ====================
MAX_STRING_REMOVALS = 2
MAX_STRING_SIZE = 12

# ==================== 初始解生成配置 ====================
USE_KMEANS_DBSCAN_INIT = True  # True: K-means++/DBSCAN聚类; False: 传统最近邻

# 第一阶段: K-means++聚类参数
N_CLUSTERS_STAGE1 = 15  # 第一阶段聚类数量 (None: 自动计算为sqrt(客户数))

# 第二阶段: DBSCAN聚类参数
DBSCAN_EPS = None  # DBSCAN邻域半径 (None: 自动计算)
DBSCAN_MIN_SAMPLES = 10  # DBSCAN核心点最小邻居数



# ==================== 混合DBSCAN配置 ====================
# Stage 2 DBSCAN聚类配置

# 是否启用混合DBSCAN（同时考虑空间距离和时间相似性）
USE_HYBRID_DBSCAN = True

# 空间距离（欧式）的权重 (0.0-1.0)
# ===== 改进：调整权重配置 =====
# 选项1：平衡配置（默认）
HYBRID_SPATIAL_WEIGHT = 0.5

# 时间相似性（DTW）的权重 (0.0-1.0)
HYBRID_TEMPORAL_WEIGHT = 0.5

# 如果想要更多空间聚类，使用：
# HYBRID_SPATIAL_WEIGHT = 0.7
# HYBRID_TEMPORAL_WEIGHT = 0.3

# 如果想要更多时间相似性聚类，使用：
# HYBRID_SPATIAL_WEIGHT = 0.3
# HYBRID_TEMPORAL_WEIGHT = 0.7

# Acceptance criterion
ACCEPTANCE_CRITERION = 'record_to_record'

# Acceptance criterion parameters (optional)
ACCEPTANCE_PARAMS = {
    'record_to_record': {},
    'simulated_annealing': {'start_temp': None, 'end_temp': 0.01},
}

# Total ALNS iterations (for compatibility)
NUM_ITERATIONS = NUM_ITERATIONS_STAGE1 + NUM_ITERATIONS_STAGE2 * 5  # Approximate

# Legacy configuration parameters (kept for compatibility)
PLOT_CLUSTERING = True


# ==================== ALNS Convergence Analysis Parameters ====================
"""
ALNS收敛性分析配置
用于测试不同迭代次数对最优解质量的影响
"""

# 收敛性分析中每个迭代配置的重复运行次数
# - 增加此值可以获得更稳定的统计结果（但计算时间增加）
# - 推荐值: 2-5
# - 如果禁用收敛分析，设置为0
CONVERGENCE_NUM_RUNS = 2

"""
启用收敛性分析标志
如果设置为True，程序会在两阶段优化后进行额外的收敛性分析
测试多个迭代次数配置，生成收敛曲线图
注：这会显著增加程序执行时间
"""
ENABLE_CONVERGENCE_ANALYSIS = True