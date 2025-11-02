
"""
接受准则配置模块
提供多种ALNS接受准则的配置和创建
"""

from alns.accept import (
    HillClimbing,
    GreatDeluge,
    RecordToRecordTravel,
    SimulatedAnnealing,
    AlwaysAccept,
    RandomAccept,
    LateAcceptanceHillClimbing,
    MovingAverageThreshold,
    NonLinearGreatDeluge
)


class AcceptanceCriteriaFactory:
    """接受准则工厂类"""

    @staticmethod
    def create(criterion_type, initial_obj, num_iterations, **kwargs):
        """
        创建接受准则

        参数:
            criterion_type: 接受准则类型
                - 'hill_climbing': 爬山算法（只接受更好的解）
                - 'simulated_annealing': 模拟退火
                - 'record_to_record': 记录到记录旅行
                - 'great_deluge': 大洪水算法
                - 'non_linear_great_deluge': 非线性大洪水算法
                - 'moving_average_threshold': 移动平均阈值
                - 'late_acceptance_hill_climbing': 延迟接受爬山算法
                - 'worse_accept': 随机接受更差解
                - 'always_accept': 接受所有解
            initial_obj: 初始解目标值
            num_iterations: 总迭代次数
            **kwargs: 各准则特定参数

        返回:
            接受准则实例
        """

        if criterion_type == 'hill_climbing':
            return AcceptanceCriteriaFactory._create_hill_climbing()

        elif criterion_type == 'simulated_annealing':
            return AcceptanceCriteriaFactory._create_simulated_annealing(
                initial_obj, num_iterations, **kwargs
            )

        elif criterion_type == 'record_to_record':
            return AcceptanceCriteriaFactory._create_record_to_record(
                initial_obj, num_iterations, **kwargs
            )

        elif criterion_type == 'non_linear_great_deluge':
            return AcceptanceCriteriaFactory._create_non_linear_great_deluge(
                initial_obj, num_iterations, **kwargs
            )

        elif criterion_type == 'moving_average_threshold':
            return AcceptanceCriteriaFactory._create_moving_average_threshold(**kwargs)

        elif criterion_type == 'late_acceptance_hill_climbing':
            return AcceptanceCriteriaFactory._create_late_acceptance_hill_climbing(**kwargs)

        elif criterion_type == 'worse_accept':
            return AcceptanceCriteriaFactory._create_worse_accept(**kwargs)

        elif criterion_type == 'always_accept':
            return AcceptanceCriteriaFactory._create_always_accept()

        else:
            raise ValueError(f"未知的接受准则类型: {criterion_type}")

    @staticmethod
    def _create_hill_climbing():
        """
        创建爬山算法接受准则

        特点: 只接受比当前解更好的解（最保守）
        适用: 问题空间较平滑，容易陷入局部最优
        """
        print("  接受准则: Hill Climbing (爬山算法)")
        print("    - 只接受更好的解")
        print("    - 最保守，容易陷入局部最优")
        return HillClimbing()

    @staticmethod
    def _create_simulated_annealing(initial_obj, num_iterations,
                                    start_temp=None, end_temp=0.01, method='exponential'):
        """
        创建模拟退火接受准则

        参数:
            start_temp: 初始温度 (None表示自动计算)
            end_temp: 终止温度
            method: 冷却方式 ('linear' 或 'exponential')

        特点: 高温时接受更差解的概率大，随温度降低而减小
        适用: 经典且强大，适用于大多数问题
        """
        if start_temp is None:
            # 自动计算初始温度：使得初始接受概率约为0.5
            start_temp = initial_obj * 0.05

        print("  接受准则: Simulated Annealing (模拟退火)")
        print(f"    - 初始温度: {start_temp:.2f}")
        print(f"    - 终止温度: {end_temp:.2f}")
        print(f"    - 冷却方式: {method}")

        return SimulatedAnnealing(start_temp, end_temp, num_iterations, method)

    @staticmethod
    def _create_record_to_record(initial_obj, num_iterations,
                                 start_threshold=None, end_threshold=0, method='linear'):
        """
        创建记录到记录旅行接受准则

        参数:
            start_threshold: 初始阈值 (相对于最佳解的偏差比例)
            end_threshold: 终止阈值
            method: 衰减方式 ('linear' 或 'exponential')

        特点: 接受在当前最佳解+阈值范围内的解
        适用: 平衡探索和利用，效果稳定
        """
        if start_threshold is None:
            start_threshold = 0.05  # 默认5%

        print("  接受准则: Record-to-Record Travel")
        print(f"    - 初始阈值: {start_threshold * 100:.1f}%")
        print(f"    - 终止阈值: {end_threshold * 100:.1f}%")
        print(f"    - 衰减方式: {method}")

        return RecordToRecordTravel.autofit(
            initial_obj, start_threshold, end_threshold, num_iterations, method
        )

    @staticmethod
    def _create_non_linear_great_deluge(initial_obj, num_iterations,
                                        alpha=1.05, beta=0.8, gamma=0.1, delta=0.05):
        """
        创建非线性大洪水算法接受准则

        参数:
            alpha: 初始水位系数 (默认1.05)
            beta: 更新因子 (默认0.8)
            gamma: 线性衰减系数 (默认0.1)
            delta: 指数衰减系数 (默认0.05)

        特点: 结合了线性和指数衰减，根据相对间隙自适应调整
        适用: 需要更灵活的水位下降策略的问题
        """
        print("  接受准则: Non-Linear Great Deluge (非线性大洪水算法)")
        print(f"    - alpha (水位系数): {alpha}")
        print(f"    - beta (更新因子): {beta}")
        print(f"    - gamma (线性系数): {gamma}")
        print(f"    - delta (指数系数): {delta}")

        return NonLinearGreatDeluge(alpha, beta, gamma, delta)

    @staticmethod
    def _create_moving_average_threshold(eta=0.5, gamma=50):
        """
        创建移动平均阈值接受准则

        参数:
            eta: 阈值因子 (0-1之间，值越大越容易接受)
            gamma: 历史窗口大小 (最近观察的解数)

        特点: 基于最近解的移动平均计算阈值，动态适应
        适用: 需要保持多样性和探索的问题
        """
        print("  接受准则: Moving Average Threshold (移动平均阈值)")
        print(f"    - eta (阈值因子): {eta}")
        print(f"    - gamma (历史窗口): {gamma}")

        return MovingAverageThreshold(eta, gamma)

    @staticmethod
    def _create_late_acceptance_hill_climbing(lookback_period=50, greedy=True, better_history=False):
        """
        创建延迟接受爬山算法接受准则

        参数:
            lookback_period: 回溯期数 (与多少迭代前的解比较)
            greedy: 是否启用贪心模式 (接受比当前更好的解)
            better_history: 是否使用更好的历史管理策略

        特点: 与若干迭代前的解比较，平衡探索和利用
        适用: 想要在Hill Climbing基础上增加灵活性的问题
        """
        print("  接受准则: Late Acceptance Hill Climbing (延迟接受爬山)")
        print(f"    - 回溯期数: {lookback_period}")
        print(f"    - 贪心模式: {greedy}")
        print(f"    - 更好历史管理: {better_history}")

        return LateAcceptanceHillClimbing(lookback_period, greedy, better_history)

    @staticmethod
    def _create_worse_accept(probability=0.1):
        """
        创建随机接受接受准则

        参数:
            probability: 接受更差解的概率 (0-1之间)

        特点: 以固定概率接受更差解，保持多样性
        适用: 需要持续探索的问题
        """
        print("  接受准则: Random Accept (随机接受)")
        print(f"    - 接受概率: {probability * 100:.1f}%")

        return RandomAccept(probability)

    @staticmethod
    def _create_always_accept():
        """
        创建总是接受接受准则

        特点: 接受所有解（包括更差的）
        适用: 完全探索模式，通常用于测试或特殊研究
        """
        print("  接受准则: Always Accept (总是接受)")
        print("    - 接受所有解")
        print("    - 最大化探索，最小化利用")

        return AlwaysAccept()



def get_acceptance_info():
    """获取所有接受准则的详细信息"""
    info = """
    ===== ALNS 接受准则说明 =====

    1. Hill Climbing (爬山算法)
       - 只接受更好的解
       - 优点: 保证目标函数单调下降
       - 缺点: 容易陷入局部最优
       - 适用: 问题空间平滑，初始解质量高

    2. Simulated Annealing (模拟退火)
       - 以温度相关的概率接受更差解
       - 公式: P(accept) = exp(-Δ/T)
       - 优点: 经典且强大，理论保证全局最优
       - 缺点: 参数调整复杂
       - 适用: 大多数优化问题

    3. Record-to-Record Travel (记录到记录旅行)
       - 接受在最佳解+阈值范围内的解
       - 阈值随迭代逐渐减小
       - 优点: 效果稳定，参数直观
       - 缺点: 可能过于保守
       - 适用: 需要稳定收敛的场景

    4. Great Deluge (大洪水算法)
       - 接受低于"水位"的解
       - 水位逐渐下降
       - 优点: 概念简单，效果好
       - 缺点: 与Record-to-Record类似
       - 适用: 大多数场景

    5. Non-Linear Great Deluge (非线性大洪水)
       - 结合线性和指数衰减方式
       - 根据相对间隙自适应调整水位
       - 优点: 灵活适应，效果优异
       - 缺点: 参数较多
       - 适用: 复杂问题，需要自适应的场景

    6. Moving Average Threshold (移动平均阈值)
       - 基于最近解的移动平均计算接受阈值
       - 动态适应当前搜索状态
       - 优点: 自适应，保持多样性
       - 缺点: 参数选择较多
       - 适用: 需要平衡探索和利用的问题

    7. Late Acceptance Hill Climbing (延迟接受爬山)
       - 与若干迭代前的解进行比较
       - 可选贪心模式接受改进解
       - 优点: 灵活性强，收敛性好
       - 缺点: 需要维护历史
       - 适用: 平衡hill climbing和探索的场景

    8. Random Accept (随机接受)
       - 以固定概率接受更差解
       - 优点: 简单，增加多样性
       - 缺点: 不随迭代调整
       - 适用: 需要持续探索的问题

    9. Always Accept (总是接受)
       - 接受所有解
       - 优点: 最大化探索
       - 缺点: 收敛慢，浪费迭代
       - 适用: 测试或特殊研究

    推荐配置:
    - 通用问题: Simulated Annealing 或 Record-to-Record
    - 快速收敛: Hill Climbing + 重启策略
    - 难题/多样性需求: Non-Linear Great Deluge 或 Moving Average Threshold
    - 平衡方案: Late Acceptance Hill Climbing
    - 纯探索测试: Always Accept
    """
    return info