
# ==================== 数据配置 ====================
INSTANCE_PATH = "../data/instances/XML100_1111_02.vrp"
SOLUTION_PATH = "../data/solutions/XML100_1111_01.sol"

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
N_CLUSTERS_STAGE1 = 5   # 第一阶段聚类数量 (None: 自动计算为sqrt(客户数))

# 第二阶段: DBSCAN聚类参数
DBSCAN_EPS = None  # DBSCAN邻域半径 (None: 自动计算)
DBSCAN_MIN_SAMPLES = 2  # DBSCAN核心点最小邻居数

# ==================== 可视化配置 ====================
USE_BEST_KNOWN_SOLUTION = False  # 是否加载和使用最佳已知解（BKS）
PLOT_BEST_SOLUTION = False      # 是否绘制最佳已知解
PLOT_INITIAL_SOLUTION = True    # 是否绘制初始解

# ==================== 输出配置 ====================
OUTPUT_DIR = "output"
SAVE_BEST_SOLUTION_PATH = f"{OUTPUT_DIR}/best_known_solution.png"
SAVE_INITIAL_SOLUTION_PATH = f"{OUTPUT_DIR}/initial_solution.png"
SAVE_FINAL_SOLUTION_PATH = f"{OUTPUT_DIR}/alns_optimized_solution.png"
SAVE_OBJECTIVES_PATH = f"{OUTPUT_DIR}/objectives_curve.png"