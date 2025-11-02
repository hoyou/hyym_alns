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
N_CLUSTERS_STAGE1 = 5  # 第一阶段聚类数量 (None: 自动计算为sqrt(客户数))

# 第二阶段: DBSCAN聚类参数
DBSCAN_EPS = None  # DBSCAN邻域半径 (None: 自动计算)
DBSCAN_MIN_SAMPLES = 2  # DBSCAN核心点最小邻居数

# ==================== 接受准则配置 ====================
# 接受准则类型选择:
# 'hill_climbing' - 爬山算法（只接受更好的解）
# 'simulated_annealing' - 模拟退火
# 'record_to_record' - 记录到记录旅行 (推荐)
# 'great_deluge' - 大洪水算法
# 'non_linear_great_deluge' - 非线性大洪水算法
# 'moving_average_threshold' - 移动平均阈值
# 'late_acceptance_hill_climbing' - 延迟接受爬山算法
# 'random_accept' - 随机接受（固定概率）
# 'always_accept' - 总是接受所有解

ACCEPTANCE_CRITERION = 'non_linear_great_deluge'  # 默认使用Record-to-Record

# 各接受准则的特定参数
ACCEPTANCE_PARAMS = {
    # ========== Hill Climbing - 无需参数 ==========
    # 只需在选择 'hill_climbing' 时使用，不需要额外参数

    # ========== Simulated Annealing 参数 ==========
    'simulated_annealing': {
        'start_temp': None,  # 初始温度 (None: 自动计算为 initial_obj * 0.05)
        'end_temp': 0.01,  # 终止温度
        'method': 'exponential'  # 冷却方式: 'linear' 或 'exponential'
    },

    # ========== Record-to-Record Travel 参数 (推荐) ==========
    'record_to_record': {
        'start_threshold': 0.05,  # 初始阈值 (相对于初始解的百分比，推荐 0.05-0.1)
        'end_threshold': 0,  # 终止阈值
        'method': 'linear'  # 衰减方式: 'linear' 或 'exponential'
    },

    # ========== Great Deluge 参数 ==========
    # 'great_deluge': {
    #     'start_threshold': 0.05,  # 初始水位高度 (相对于初始解的百分比)
    #     'end_threshold': 0,  # 终止水位高度
    #     'method': 'linear'  # 水位下降方式: 'linear' 或 'exponential'
    # },

    # ========== Non-Linear Great Deluge 参数 ==========
    'non_linear_great_deluge': {
        'alpha': 1.05,  # 初始水位系数 (> 1，推荐 1.05-1.1)
        'beta': 0.8,  # 更新因子 (0-1之间，推荐 0.7-0.9)
        'gamma': 0.1,  # 线性衰减系数 (推荐 0.05-0.2)
        'delta': 0.05  # 指数衰减系数 (推荐 0.01-0.1)
    },

    # ========== Moving Average Threshold 参数 ==========
    'moving_average_threshold': {
        'eta': 0.5,  # 阈值因子 (0-1之间，值越大越容易接受，推荐 0.3-0.7)
        'gamma': 50  # 历史窗口大小 (最近观察的解数，推荐 30-100)
    },

    # ========== Late Acceptance Hill Climbing 参数 ==========
    'late_acceptance_hill_climbing': {
        'lookback_period': 50,  # 回溯期数 (与多少迭代前的解比较，推荐 30-100)
        'greedy': True,  # 是否启用贪心模式 (接受比当前更好的解)
        'better_history': False  # 是否使用更好的历史管理策略
    },

    # ========== Random Accept 参数 ==========
    'random_accept': {
        'probability': 0.1  # 接受更差解的概率 (0-1之间，推荐 0.05-0.2)
    },

    # ========== Always Accept - 无需参数 ==========
    # 只需在选择 'always_accept' 时使用，不需要额外参数
}

# ==================== 接受准则推荐配置 ====================
# 以下为不同应用场景下的推荐参数组合
ACCEPTANCE_PRESETS = {
    # 保守策略：快速收敛，容易陷入局部最优
    'conservative': {
        'criterion': 'hill_climbing',
        'params': {}
    },

    # 平衡策略：介于探索和利用之间（推荐用于大多数问题）
    'balanced': {
        'criterion': 'record_to_record',
        'params': {
            'start_threshold': 0.08,
            'end_threshold': 0,
            'method': 'linear'
        }
    },

    # 激进策略：更多探索，接受更差的解
    'aggressive': {
        'criterion': 'simulated_annealing',
        'params': {
            'start_temp': None,
            'end_temp': 0.01,
            'method': 'exponential'
        }
    },

    # 灵活策略：根据最近解自适应调整
    'adaptive': {
        'criterion': 'moving_average_threshold',
        'params': {
            'eta': 0.6,
            'gamma': 50
        }
    },

    # 延迟策略：在爬山基础上增加灵活性
    'delayed': {
        'criterion': 'late_acceptance_hill_climbing',
        'params': {
            'lookback_period': 50,
            'greedy': True,
            'better_history': False
        }
    },

    # 非线性策略：复杂问题的自适应方案
    'nonlinear': {
        'criterion': 'non_linear_great_deluge',
        'params': {
            'alpha': 1.05,
            'beta': 0.8,
            'gamma': 0.1,
            'delta': 0.05
        }
    },

    # 探索策略：最大化多样性和探索
    'exploration': {
        'criterion': 'always_accept',
        'params': {}
    },

    # 测试策略：用于快速验证算法
    'test': {
        'criterion': 'great_deluge',
        'params': {
            'start_threshold': 0.1,
            'end_threshold': 0,
            'method': 'linear'
        }
    }
}

# ==================== 可视化配置 ====================
USE_BEST_KNOWN_SOLUTION = True  # 是否加载和使用最佳已知解（BKS）
PLOT_BEST_SOLUTION = False  # 是否绘制最佳已知解
PLOT_INITIAL_SOLUTION = True  # 是否绘制初始解

# ==================== 输出配置 ====================
OUTPUT_DIR = "output"
SAVE_BEST_SOLUTION_PATH = f"{OUTPUT_DIR}/best_known_solution.png"
SAVE_INITIAL_SOLUTION_PATH = f"{OUTPUT_DIR}/initial_solution.png"
SAVE_FINAL_SOLUTION_PATH = f"{OUTPUT_DIR}/alns_optimized_solution.png"
SAVE_OBJECTIVES_PATH = f"{OUTPUT_DIR}/objectives_curve.png"