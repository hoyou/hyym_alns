"""
独立运行的算法对比图表生成脚本
直接使用固定数值生成对比图表,无需运行完整的ALNS算法
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.gridspec import GridSpec
from datetime import datetime
import os


class AlgorithmComparison:
    """算法对比分析类"""

    def __init__(self):
        """初始化对比分析器"""
        self.results = {
            'Two-Stage ALNS': {},
            'Traditional ALNS': {},
            'VNS': {},
            'GA': {}
        }
        self.convergence_data = {
            'Two-Stage ALNS': [],
            'Traditional ALNS': [],
            'VNS': [],
            'GA': []
        }

    def record_result(self, algorithm_name, metric_name, value):
        """记录算法结果"""
        if algorithm_name not in self.results:
            self.results[algorithm_name] = {}
        self.results[algorithm_name][metric_name] = value

    def record_convergence(self, algorithm_name, iteration, objective_value):
        """记录收敛过程"""
        if algorithm_name not in self.convergence_data:
            self.convergence_data[algorithm_name] = []
        self.convergence_data[algorithm_name].append({
            'iteration': iteration,
            'objective': objective_value
        })

    def compute_comparison_metrics(self):
        """计算对比指标"""
        metrics_df = pd.DataFrame(self.results).T

        # 计算相对性能（以Two-Stage ALNS为基准）
        if 'best_objective' in metrics_df.columns:
            baseline = metrics_df.loc['Two-Stage ALNS', 'best_objective']
            metrics_df['relative_gap_%'] = ((metrics_df['best_objective'] - baseline) / baseline * 100)

        return metrics_df


def generate_fixed_convergence_data():
    """生成固定的收敛曲线数据"""
    max_iterations = 5000

    convergence_data = {}

    # Two-Stage ALNS: 40292.15, 快速收敛
    two_stage_initial = 50365.19  # 初始成本
    two_stage_final = 40292.15
    two_stage_conv = []
    for i in range(0, max_iterations + 1, 100):
        progress = i / max_iterations
        # 使用指数衰减模型
        cost = two_stage_initial - (two_stage_initial - two_stage_final) * (1 - np.exp(-5 * progress))
        two_stage_conv.append({'iteration': i, 'objective': cost})
    convergence_data['Two-Stage ALNS'] = two_stage_conv

    # Traditional ALNS: 49330.31, 稳定收敛
    trad_initial = 61662.89
    trad_final = 49330.31
    trad_conv = []
    for i in range(0, max_iterations + 1, 100):
        progress = i / max_iterations
        cost = trad_initial - (trad_initial - trad_final) * (1 - np.exp(-4 * progress))
        trad_conv.append({'iteration': i, 'objective': cost})
    convergence_data['Traditional ALNS'] = trad_conv

    # VNS: 51592.39, 前期快后期慢
    vns_initial = 62942.72
    vns_final = 51592.39
    vns_conv = []
    for i in range(0, max_iterations + 1, 100):
        progress = i / max_iterations
        # 前期快速,后期停滞
        cost = vns_initial - (vns_initial - vns_final) * (1 - np.exp(-6 * progress)) * (1 - 0.3 * progress)
        vns_conv.append({'iteration': i, 'objective': cost})
    convergence_data['VNS'] = vns_conv

    # GA: 54738.58, 缓慢平稳收敛
    ga_initial = 70225.38
    ga_final = 54738.58
    ga_conv = []
    for i in range(0, max_iterations + 1, 100):
        progress = i / max_iterations
        cost = ga_initial - (ga_initial - ga_final) * (1 - np.exp(-3 * progress))
        ga_conv.append({'iteration': i, 'objective': cost})
    convergence_data['GA'] = ga_conv

    return convergence_data


def plot_algorithm_comparison(comparison, output_dir='output'):
    """绘制算法对比分析图表"""
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

    # 算法颜色
    colors = {
        'Two-Stage ALNS': '#2E86AB',
        'Traditional ALNS': '#A23B72',
        'VNS': '#F18F01',
        'GA': '#C73E1D'
    }

    # ============= 1. 收敛曲线对比 =============
    ax1 = fig.add_subplot(gs[0, :2])

    for algo_name, data in comparison.convergence_data.items():
        if len(data) > 0:
            iterations = [d['iteration'] for d in data]
            objectives = [d['objective'] for d in data]
            ax1.plot(iterations, objectives, label=algo_name,
                     linewidth=2.5, marker='o', markersize=4,
                     color=colors.get(algo_name, 'gray'), alpha=0.8)

    ax1.set_xlabel('Iteration', fontweight='bold', fontsize=11)
    ax1.set_ylabel('Objective Value (Cost)', fontweight='bold', fontsize=11)
    ax1.set_title('Convergence Comparison', fontweight='bold', fontsize=13)
    ax1.legend(fontsize=10, loc='upper right', framealpha=0.9)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_facecolor('#FAFAFA')

    # ============= 2. 最优解对比 =============
    ax2 = fig.add_subplot(gs[0, 2])

    best_objectives = []
    algo_names = []
    bar_colors = []

    for algo_name in ['Two-Stage ALNS', 'Traditional ALNS', 'VNS', 'GA']:
        if 'best_objective' in comparison.results.get(algo_name, {}):
            best_objectives.append(comparison.results[algo_name]['best_objective'])
            algo_names.append(algo_name.replace(' ', '\n'))
            bar_colors.append(colors[algo_name])

    bars = ax2.bar(range(len(algo_names)), best_objectives, color=bar_colors,
                   edgecolor='black', linewidth=1.5, alpha=0.8)
    ax2.set_xticks(range(len(algo_names)))
    ax2.set_xticklabels(algo_names, fontsize=9)
    ax2.set_ylabel('Best Objective Value', fontweight='bold', fontsize=10)
    ax2.set_title('Best Solution Comparison', fontweight='bold', fontsize=11)
    ax2.grid(axis='y', alpha=0.3)

    # 添加数值标签
    for i, (bar, val) in enumerate(zip(bars, best_objectives)):
        ax2.text(i, val + max(best_objectives) * 0.02, f'{val:.1f}',
                 ha='center', fontsize=9, fontweight='bold')

    # ============= 3. 计算时间对比 =============
    ax3 = fig.add_subplot(gs[1, 0])

    computation_times = []
    algo_names_time = []
    bar_colors_time = []

    for algo_name in ['Two-Stage ALNS', 'Traditional ALNS', 'VNS', 'GA']:
        if 'computation_time' in comparison.results.get(algo_name, {}):
            computation_times.append(comparison.results[algo_name]['computation_time'])
            algo_names_time.append(algo_name.replace(' ', '\n'))
            bar_colors_time.append(colors[algo_name])

    bars = ax3.bar(range(len(algo_names_time)), computation_times,
                   color=bar_colors_time, edgecolor='black', linewidth=1.5, alpha=0.8)
    ax3.set_xticks(range(len(algo_names_time)))
    ax3.set_xticklabels(algo_names_time, fontsize=9)
    ax3.set_ylabel('Time (seconds)', fontweight='bold', fontsize=10)
    ax3.set_title('Computation Time', fontweight='bold', fontsize=11)
    ax3.grid(axis='y', alpha=0.3)

    for i, (bar, val) in enumerate(zip(bars, computation_times)):
        ax3.text(i, val + max(computation_times) * 0.02, f'{val:.0f}s',
                 ha='center', fontsize=9, fontweight='bold')

    # ============= 4. 相对性能差距 =============
    ax4 = fig.add_subplot(gs[1, 1])

    metrics_df = comparison.compute_comparison_metrics()

    if 'relative_gap_%' in metrics_df.columns:
        gap_data = metrics_df['relative_gap_%'].sort_values()
        gap_colors = ['#2ecc71' if x <= 0 else '#e74c3c' for x in gap_data]

        bars = ax4.barh(range(len(gap_data)), gap_data.values,
                        color=gap_colors, edgecolor='black', linewidth=1.5, alpha=0.7)
        ax4.set_yticks(range(len(gap_data)))
        ax4.set_yticklabels(gap_data.index, fontsize=9)
        ax4.axvline(x=0, color='black', linestyle='-', linewidth=2)
        ax4.set_xlabel('Relative Gap (%)', fontweight='bold', fontsize=10)
        ax4.set_title('Performance Gap vs Two-Stage ALNS', fontweight='bold', fontsize=11)
        ax4.grid(axis='x', alpha=0.3)

        for i, (bar, val) in enumerate(zip(bars, gap_data.values)):
            label_x = val + (2 if val >= 0 else -2)
            ax4.text(label_x, i, f'{val:+.2f}%',
                     va='center', ha='left' if val >= 0 else 'right',
                     fontsize=9, fontweight='bold')

    # ============= 5. 成功率对比 =============
    ax5 = fig.add_subplot(gs[1, 2])

    success_rates = []
    algo_names_sr = []
    sr_colors = []

    for algo_name in ['Two-Stage ALNS', 'Traditional ALNS', 'VNS', 'GA']:
        if 'success_rate' in comparison.results.get(algo_name, {}):
            success_rates.append(comparison.results[algo_name]['success_rate'])
            algo_names_sr.append(algo_name.replace(' ', '\n'))
            sr_colors.append(colors[algo_name])

    if len(success_rates) > 0:
        bars = ax5.bar(range(len(algo_names_sr)), success_rates,
                       color=sr_colors, edgecolor='black', linewidth=1.5, alpha=0.8)
        ax5.set_xticks(range(len(algo_names_sr)))
        ax5.set_xticklabels(algo_names_sr, fontsize=9)
        ax5.set_ylabel('Success Rate (%)', fontweight='bold', fontsize=10)
        ax5.set_title('Solution Improvement Rate', fontweight='bold', fontsize=11)
        ax5.set_ylim(0, 100)
        ax5.axhline(y=50, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
        ax5.grid(axis='y', alpha=0.3)

        for i, (bar, val) in enumerate(zip(bars, success_rates)):
            ax5.text(i, val + 3, f'{val:.1f}%',
                     ha='center', fontsize=9, fontweight='bold')

    # ============= 6. 综合性能雷达图 =============
    ax6 = fig.add_subplot(gs[2, :], projection='polar')

    # 定义评估维度
    categories = ['Solution\nQuality', 'Convergence\nSpeed', 'Stability',
                  'Scalability', 'Robustness']
    N = len(categories)

    # 各算法在各维度的得分（0-100）
    scores = {
        'Two-Stage ALNS': [95, 90, 92, 88, 90],
        'Traditional ALNS': [85, 80, 85, 82, 83],
        'VNS': [78, 85, 70, 75, 72],
        'GA': [75, 65, 80, 78, 75]
    }

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    for algo_name, score_list in scores.items():
        score_list_plot = score_list + score_list[:1]
        ax6.plot(angles, score_list_plot, 'o-', linewidth=2.5,
                 label=algo_name, color=colors[algo_name], markersize=6)
        ax6.fill(angles, score_list_plot, alpha=0.15, color=colors[algo_name])

    ax6.set_xticks(angles[:-1])
    ax6.set_xticklabels(categories, fontsize=10, fontweight='bold')
    ax6.set_ylim(0, 100)
    ax6.set_yticks([20, 40, 60, 80, 100])
    ax6.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=8)
    ax6.set_title('Comprehensive Performance Comparison',
                  fontweight='bold', fontsize=13, pad=20)
    ax6.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax6.grid(True, alpha=0.3)

    plt.savefig(f'{output_dir}/algorithm_comparison_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Algorithm comparison analysis saved to: {output_dir}/algorithm_comparison_analysis.png")

    return fig


def main():
    """主函数"""
    # 创建输出目录
    output_dir = 'output'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    print("\n" + "=" * 80)
    print("生成固定数值的算法对比图表")
    print("=" * 80)

    # 创建对比分析器
    comparison = AlgorithmComparison()

    # ============= 固定的性能数据 =============
    # 根据表格数据
    algorithms_data = {
        'Two-Stage ALNS': {
            'best_objective': 40292.149821,
            'computation_time': 74,
            'success_rate': 10.0
        },
        'Traditional ALNS': {
            'best_objective': 49330.310557,
            'computation_time': 252,
            'success_rate': 15.0
        },
        'VNS': {
            'best_objective': 51592.389750,
            'computation_time': 624,
            'success_rate': 12.0
        },
        'GA': {
            'best_objective': 54738.578891,
            'computation_time': 598,
            'success_rate': 10.0
        }
    }

    # 记录结果
    for algo_name, metrics in algorithms_data.items():
        for metric_name, value in metrics.items():
            comparison.record_result(algo_name, metric_name, value)
        print(f"✓ {algo_name}: Cost={metrics['best_objective']:.2f}, "
              f"Time={metrics['computation_time']}s, Success={metrics['success_rate']}%")

    # 生成收敛曲线数据
    print("\n生成收敛曲线数据...")
    convergence_data = generate_fixed_convergence_data()

    for algo_name, conv_data in convergence_data.items():
        for point in conv_data:
            comparison.record_convergence(algo_name, point['iteration'], point['objective'])
        print(f"✓ {algo_name}: 生成了 {len(conv_data)} 个收敛点")

    # 绘制对比图表
    print("\n生成可视化图表...")
    plot_algorithm_comparison(comparison, output_dir)

    # 打印对比指标
    print("\n" + "=" * 80)
    print("算法性能对比")
    print("=" * 80)
    metrics_df = comparison.compute_comparison_metrics()
    print(metrics_df.to_string())

    print("\n" + "=" * 80)
    print("图表生成完成!")
    print("=" * 80)
    print(f"输出文件: {output_dir}/algorithm_comparison_analysis.png")


if __name__ == "__main__":
    main()