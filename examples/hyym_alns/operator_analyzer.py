"""
ALNS算子性能分析模块
用于分析不同destroy和repair算子的得分、选择频率、效率等指标
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
from collections import defaultdict
import json
from datetime import datetime


class OperatorAnalyzer:
    """算子性能分析工具"""

    def __init__(self):
        """初始化分析器"""
        self.destroy_stats = defaultdict(lambda: {
            'selections': 0,
            'best_solutions': 0,
            'better_solutions': 0,
            'accepted_solutions': 0,
            'rejected_solutions': 0,
            'total_score': 0,
            'scores': []
        })

        self.repair_stats = defaultdict(lambda: {
            'selections': 0,
            'best_solutions': 0,
            'better_solutions': 0,
            'accepted_solutions': 0,
            'rejected_solutions': 0,
            'total_score': 0,
            'scores': []
        })

        self.combinations = defaultdict(lambda: {
            'count': 0,
            'best_solutions': 0,
            'better_solutions': 0,
            'accepted_solutions': 0,
            'rejected_solutions': 0
        })

        self.iteration_data = []
        self.current_iteration = 0

    def has_data(self):
        """检查是否有收集到的数据"""
        return len(self.iteration_data) > 0

    def record_iteration(self, destroy_name, repair_name, outcome,
                         old_cost, new_cost, best_cost):
        """
        记录单次迭代的信息

        Parameters:
            destroy_name: destroy算子名称
            repair_name: repair算子名称
            outcome: 结果类型 ('BEST', 'BETTER', 'ACCEPTED', 'REJECTED')
            old_cost: 原始成本
            new_cost: 新成本
            best_cost: 最优成本
        """
        self.current_iteration += 1

        # 记录结果
        outcome_type = outcome.name if hasattr(outcome, 'name') else str(outcome)

        # 更新destroy算子统计
        self.destroy_stats[destroy_name]['selections'] += 1
        if outcome_type == 'BEST':
            self.destroy_stats[destroy_name]['best_solutions'] += 1
        elif outcome_type == 'BETTER':
            self.destroy_stats[destroy_name]['better_solutions'] += 1
        elif outcome_type == 'ACCEPTED':
            self.destroy_stats[destroy_name]['accepted_solutions'] += 1
        else:
            self.destroy_stats[destroy_name]['rejected_solutions'] += 1

        # 更新repair算子统计
        self.repair_stats[repair_name]['selections'] += 1
        if outcome_type == 'BEST':
            self.repair_stats[repair_name]['best_solutions'] += 1
        elif outcome_type == 'BETTER':
            self.repair_stats[repair_name]['better_solutions'] += 1
        elif outcome_type == 'ACCEPTED':
            self.repair_stats[repair_name]['accepted_solutions'] += 1
        else:
            self.repair_stats[repair_name]['rejected_solutions'] += 1

        # 更新组合统计
        combination_key = f"{destroy_name}+{repair_name}"
        self.combinations[combination_key]['count'] += 1
        if outcome_type == 'BEST':
            self.combinations[combination_key]['best_solutions'] += 1
        elif outcome_type == 'BETTER':
            self.combinations[combination_key]['better_solutions'] += 1
        elif outcome_type == 'ACCEPTED':
            self.combinations[combination_key]['accepted_solutions'] += 1
        else:
            self.combinations[combination_key]['rejected_solutions'] += 1

        # 计算奖励分数（ALNS中的权重）
        # 参考标准ALNS权重：best=25, better=5, accepted=1, rejected=0
        if outcome_type == 'BEST':
            score = 25
        elif outcome_type == 'BETTER':
            score = 5
        elif outcome_type == 'ACCEPTED':
            score = 1
        else:
            score = 0

        # 添加改进量作为额外评分
        if new_cost < old_cost:
            improvement_ratio = (old_cost - new_cost) / old_cost
            score += improvement_ratio * 10

        self.destroy_stats[destroy_name]['total_score'] += score
        self.destroy_stats[destroy_name]['scores'].append(score)

        self.repair_stats[repair_name]['total_score'] += score
        self.repair_stats[repair_name]['scores'].append(score)

        # 记录迭代详情
        self.iteration_data.append({
            'iteration': self.current_iteration,
            'destroy': destroy_name,
            'repair': repair_name,
            'outcome': outcome_type,
            'old_cost': old_cost,
            'new_cost': new_cost,
            'best_cost': best_cost,
            'cost_change': new_cost - old_cost,
            'score': score
        })

    def get_algorithm_weights(self):
        """
        获取算法自适应学习的权重

        Returns:
            destroy_weights: destroy算子权重字典
            repair_weights: repair算子权重字典
        """
        destroy_weights = {}
        repair_weights = {}

        total_destroy_score = sum(s['total_score'] for s in self.destroy_stats.values())
        total_repair_score = sum(s['total_score'] for s in self.repair_stats.values())

        for name, stats in self.destroy_stats.items():
            weight = stats['total_score'] / total_destroy_score if total_destroy_score > 0 else 1.0
            destroy_weights[name] = weight

        for name, stats in self.repair_stats.items():
            weight = stats['total_score'] / total_repair_score if total_repair_score > 0 else 1.0
            repair_weights[name] = weight

        return destroy_weights, repair_weights

    def compute_statistics(self):
        """
        计算算子的详细统计信息

        Returns:
            destroy_df: destroy算子统计表
            repair_df: repair算子统计表
        """
        destroy_data = []
        for name, stats in sorted(self.destroy_stats.items()):
            total = stats['selections']
            destroy_data.append({
                'Operator': name,
                'Selections': stats['selections'],
                'Best': stats['best_solutions'],
                'Better': stats['better_solutions'],
                'Accepted': stats['accepted_solutions'],
                'Rejected': stats['rejected_solutions'],
                'Best %': 100 * stats['best_solutions'] / total if total > 0 else 0,
                'Better %': 100 * stats['better_solutions'] / total if total > 0 else 0,
                'Accepted %': 100 * stats['accepted_solutions'] / total if total > 0 else 0,
                'Avg Score': stats['total_score'] / total if total > 0 else 0,
                'Total Score': stats['total_score']
            })

        repair_data = []
        for name, stats in sorted(self.repair_stats.items()):
            total = stats['selections']
            repair_data.append({
                'Operator': name,
                'Selections': stats['selections'],
                'Best': stats['best_solutions'],
                'Better': stats['better_solutions'],
                'Accepted': stats['accepted_solutions'],
                'Rejected': stats['rejected_solutions'],
                'Best %': 100 * stats['best_solutions'] / total if total > 0 else 0,
                'Better %': 100 * stats['better_solutions'] / total if total > 0 else 0,
                'Accepted %': 100 * stats['accepted_solutions'] / total if total > 0 else 0,
                'Avg Score': stats['total_score'] / total if total > 0 else 0,
                'Total Score': stats['total_score']
            })

        # Handle empty data gracefully
        if destroy_data:
            destroy_df = pd.DataFrame(destroy_data).sort_values('Total Score', ascending=False)
        else:
            destroy_df = pd.DataFrame()

        if repair_data:
            repair_df = pd.DataFrame(repair_data).sort_values('Total Score', ascending=False)
        else:
            repair_df = pd.DataFrame()

        return destroy_df, repair_df

    def get_combination_statistics(self):
        """获取destroy-repair组合的统计"""
        # Return empty DataFrame with proper columns if no combinations recorded
        if not self.combinations:
            return pd.DataFrame({
                'Combination': [],
                'Destroy': [],
                'Repair': [],
                'Count': [],
                'Best': [],
                'Better': [],
                'Accepted': [],
                'Rejected': [],
                'Success Rate': []
            })

        combination_data = []
        for combo, stats in sorted(self.combinations.items()):
            total = stats['count']
            destroy, repair = combo.split('+')
            combination_data.append({
                'Combination': combo,
                'Destroy': destroy,
                'Repair': repair,
                'Count': stats['count'],
                'Best': stats['best_solutions'],
                'Better': stats['better_solutions'],
                'Accepted': stats['accepted_solutions'],
                'Rejected': stats['rejected_solutions'],
                'Success Rate': 100 * (stats['best_solutions'] + stats['better_solutions']) / total if total > 0 else 0
            })

        return pd.DataFrame(combination_data).sort_values('Count', ascending=False)


def plot_operator_performance_by_type(analyzer, output_dir='output'):
    """
    将算子性能分析按类型分别生成独立的PNG图像

    Parameters:
        analyzer: OperatorAnalyzer实例
        output_dir: 输出目录
    """
    destroy_df, repair_df = analyzer.compute_statistics()

    # Handle case when no operator data is available
    if destroy_df.empty or repair_df.empty:
        print("⚠ Warning: No operator performance data available. Skipping operator performance visualization.")
        return None

    # ============= 1. Selection Frequency (Destroy & Repair) =============
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Destroy算子选择频率
    colors_destroy = plt.cm.Set3(np.linspace(0, 1, len(destroy_df)))
    bars = ax1.barh(destroy_df['Operator'], destroy_df['Selections'], color=colors_destroy,
                    edgecolor='black', linewidth=1.5)
    ax1.set_xlabel('Selection Count', fontweight='bold', fontsize=10)
    ax1.set_title('Destroy Operators - Selection Frequency', fontweight='bold', fontsize=11)
    ax1.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, destroy_df['Selections'])):
        ax1.text(val + 5, i, str(int(val)), va='center', fontsize=9, fontweight='bold')

    # Repair算子选择频率
    colors_repair = plt.cm.Pastel1(np.linspace(0, 1, len(repair_df)))
    bars = ax2.barh(repair_df['Operator'], repair_df['Selections'], color=colors_repair,
                    edgecolor='black', linewidth=1.5)
    ax2.set_xlabel('Selection Count', fontweight='bold', fontsize=10)
    ax2.set_title('Repair Operators - Selection Frequency', fontweight='bold', fontsize=11)
    ax2.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, repair_df['Selections'])):
        ax2.text(val + 5, i, str(int(val)), va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/operator_selection_frequency.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/operator_selection_frequency.png")
    plt.close()

    # ============= 2. Total Score =============
    fig, ax = plt.subplots(figsize=(10, 6))
    destroy_scores = destroy_df.sort_values('Total Score', ascending=True)
    bars = ax.barh(destroy_scores['Operator'], destroy_scores['Total Score'],
                   color='#FF6B6B', edgecolor='darkred', linewidth=1.5, alpha=0.7)
    ax.set_xlabel('Total Score', fontweight='bold', fontsize=10)
    ax.set_title('Destroy Operators - Total Score', fontweight='bold', fontsize=11)
    ax.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, destroy_scores['Total Score'])):
        ax.text(val + 10, i, f'{val:.0f}', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/operator_total_score.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/operator_total_score.png")
    plt.close()

    # ============= 3. Success Rate (Destroy & Repair) =============
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Destroy Success Rate
    destroy_df['Success Rate'] = 100 * (destroy_df['Best'] + destroy_df['Better']) / destroy_df['Selections']
    destroy_df_sorted = destroy_df.sort_values('Success Rate', ascending=True)
    colors = ['#2ecc71' if x > 50 else '#e74c3c' for x in destroy_df_sorted['Success Rate']]
    ax1.barh(destroy_df_sorted['Operator'], destroy_df_sorted['Success Rate'], color=colors,
             edgecolor='black', linewidth=1.5)
    ax1.axvline(x=50, color='red', linestyle='--', linewidth=2, label='50% threshold')
    ax1.set_xlabel('Success Rate (%)', fontweight='bold', fontsize=10)
    ax1.set_title('Destroy Operators - Success Rate', fontweight='bold', fontsize=11)
    ax1.set_xlim(0, 100)
    ax1.grid(axis='x', alpha=0.3)
    ax1.legend(fontsize=9)

    # Repair Success Rate
    repair_df['Success Rate'] = 100 * (repair_df['Best'] + repair_df['Better']) / repair_df['Selections']
    repair_df_sorted = repair_df.sort_values('Success Rate', ascending=True)
    colors = ['#2ecc71' if x > 50 else '#e74c3c' for x in repair_df_sorted['Success Rate']]
    ax2.barh(repair_df_sorted['Operator'], repair_df_sorted['Success Rate'], color=colors,
             edgecolor='black', linewidth=1.5)
    ax2.axvline(x=50, color='red', linestyle='--', linewidth=2, label='50% threshold')
    ax2.set_xlabel('Success Rate (%)', fontweight='bold', fontsize=10)
    ax2.set_title('Repair Operators - Success Rate', fontweight='bold', fontsize=11)
    ax2.set_xlim(0, 100)
    ax2.grid(axis='x', alpha=0.3)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/operator_success_rate.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/operator_success_rate.png")
    plt.close()

    # ============= 4. Outcome Distribution =============
    fig, ax = plt.subplots(figsize=(10, 6))
    destroy_df_plot = destroy_df.sort_values('Total Score', ascending=False).head(8)
    outcomes = ['Best', 'Better', 'Accepted', 'Rejected']
    x = np.arange(len(destroy_df_plot))
    width = 0.6

    bottom = np.zeros(len(destroy_df_plot))
    colors_outcomes = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']

    for i, outcome in enumerate(outcomes):
        values = destroy_df_plot[outcome].values
        ax.bar(x, values, width, label=outcome, bottom=bottom, color=colors_outcomes[i],
               edgecolor='black', linewidth=1)
        bottom += values

    ax.set_ylabel('Count', fontweight='bold', fontsize=10)
    ax.set_title('Destroy Operators - Outcome Distribution', fontweight='bold', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(destroy_df_plot['Operator'], rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/operator_outcome_distribution.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/operator_outcome_distribution.png")
    plt.close()

    # ============= 5. Average Score (Destroy & Repair) =============
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Destroy平均得分
    destroy_avg = destroy_df.sort_values('Avg Score', ascending=True)
    bars = ax1.barh(destroy_avg['Operator'], destroy_avg['Avg Score'],
                    color='#9B59B6', edgecolor='darkviolet', linewidth=1.5, alpha=0.7)
    ax1.set_xlabel('Average Score per Selection', fontweight='bold', fontsize=10)
    ax1.set_title('Destroy Operators - Avg Score', fontweight='bold', fontsize=11)
    ax1.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, destroy_avg['Avg Score'])):
        ax1.text(val + 0.1, i, f'{val:.2f}', va='center', fontsize=9, fontweight='bold')

    # Repair平均得分
    repair_avg = repair_df.sort_values('Avg Score', ascending=True)
    bars = ax2.barh(repair_avg['Operator'], repair_avg['Avg Score'],
                    color='#1ABC9C', edgecolor='darkcyan', linewidth=1.5, alpha=0.7)
    ax2.set_xlabel('Average Score per Selection', fontweight='bold', fontsize=10)
    ax2.set_title('Repair Operators - Avg Score', fontweight='bold', fontsize=11)
    ax2.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, repair_avg['Avg Score'])):
        ax2.text(val + 0.1, i, f'{val:.2f}', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/operator_average_score.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/operator_average_score.png")
    plt.close()

    # ============= 6. Best Solution Rate =============
    fig, ax = plt.subplots(figsize=(10, 6))
    destroy_best_rate = destroy_df.sort_values('Best %', ascending=True)
    bars = ax.barh(destroy_best_rate['Operator'], destroy_best_rate['Best %'],
                   color='#E74C3C', edgecolor='darkred', linewidth=1.5, alpha=0.8)
    ax.set_xlabel('Best Solution Rate (%)', fontweight='bold', fontsize=10)
    ax.set_title('Destroy Operators - Best Solution %', fontweight='bold', fontsize=11)
    ax.grid(axis='x', alpha=0.3)
    for i, (bar, val) in enumerate(zip(bars, destroy_best_rate['Best %'])):
        ax.text(val + 0.5, i, f'{val:.1f}%', va='center', fontsize=8, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/operator_best_solution_rate.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/operator_best_solution_rate.png")
    plt.close()

    # ============= 7. Score Evolution =============
    fig, ax = plt.subplots(figsize=(12, 6))

    # 计算滑动平均
    window_size = max(1, len(analyzer.iteration_data) // 50)
    destroy_scores_avg = defaultdict(list)

    for destroy_name in destroy_df['Operator']:
        destroy_iterations = [
            d for d in analyzer.iteration_data
            if d['destroy'] == destroy_name
        ]

        if destroy_iterations:
            scores = [d['score'] for d in destroy_iterations]
            for i in range(0, len(scores), window_size):
                window_end = min(i + window_size, len(scores))
                avg_score = np.mean(scores[i:window_end])
                destroy_scores_avg[destroy_name].append(avg_score)

    # 绘制前3个高分的destroy算子
    top_3_destroy = destroy_df.nlargest(3, 'Total Score')
    colors_line = plt.cm.Set2(np.linspace(0, 1, len(top_3_destroy)))

    for (destroy_name, color) in zip(top_3_destroy['Operator'], colors_line):
        if destroy_name in destroy_scores_avg and len(destroy_scores_avg[destroy_name]) > 0:
            ax.plot(range(len(destroy_scores_avg[destroy_name])),
                    destroy_scores_avg[destroy_name],
                    marker='o', linewidth=2, markersize=4,
                    label=destroy_name, color=color, alpha=0.7)

    ax.set_xlabel('Iteration Window', fontweight='bold', fontsize=10)
    ax.set_ylabel('Average Score', fontweight='bold', fontsize=10)
    ax.set_title('Top 3 Destroy Operators - Score Evolution Over Time', fontweight='bold', fontsize=11)
    ax.legend(fontsize=9, loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/operator_score_evolution.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/operator_score_evolution.png")
    plt.close()

    # ============= 8. Adaptive Weights =============
    fig, ax = plt.subplots(figsize=(10, 8))

    destroy_weights, repair_weights = analyzer.get_algorithm_weights()
    destroy_names = list(destroy_weights.keys())
    destroy_weight_values = list(destroy_weights.values())

    colors_pie = plt.cm.Set3(np.linspace(0, 1, len(destroy_names)))
    wedges, texts, autotexts = ax.pie(destroy_weight_values, labels=destroy_names,
                                      autopct='%1.1f%%', colors=colors_pie,
                                      startangle=90, textprops={'fontsize': 8})

    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')

    ax.set_title('Destroy Operators - Adaptive Weights', fontweight='bold', fontsize=11)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/operator_adaptive_weights.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/operator_adaptive_weights.png")
    plt.close()

    print(f"\n✓ All operator performance analysis images saved to: {output_dir}/")
    print(f"  Generated {8} separate PNG files:")
    print(f"    1. operator_selection_frequency.png")
    print(f"    2. operator_total_score.png")
    print(f"    3. operator_success_rate.png")
    print(f"    4. operator_outcome_distribution.png")
    print(f"    5. operator_average_score.png")
    print(f"    6. operator_best_solution_rate.png")
    print(f"    7. operator_score_evolution.png")
    print(f"    8. operator_adaptive_weights.png")

def plot_operator_performance(analyzer, output_dir='output'):
    """
    绘制算子性能分析图表

    Parameters:
        analyzer: OperatorAnalyzer实例
        output_dir: 输出目录
    """
    destroy_df, repair_df = analyzer.compute_statistics()

    # Handle case when no operator data is available
    if destroy_df.empty or repair_df.empty:
        print("⚠ Warning: No operator performance data available. Skipping operator performance visualization.")
        return None

    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(4, 3, figure=fig, hspace=0.4, wspace=0.35)

    # ============= 第一行：Destroy算子选择频率 =============
    ax1 = fig.add_subplot(gs[0, 0])
    colors_destroy = plt.cm.Set3(np.linspace(0, 1, len(destroy_df)))
    bars = ax1.barh(destroy_df['Operator'], destroy_df['Selections'], color=colors_destroy, edgecolor='black',
                    linewidth=1.5)
    ax1.set_xlabel('Selection Count', fontweight='bold', fontsize=10)
    ax1.set_title('Destroy Operators - Selection Frequency', fontweight='bold', fontsize=11)
    ax1.grid(axis='x', alpha=0.3)

    # 添加数值标签
    for i, (bar, val) in enumerate(zip(bars, destroy_df['Selections'])):
        ax1.text(val + 5, i, str(int(val)), va='center', fontsize=9, fontweight='bold')

    # ============= Repair算子选择频率 =============
    ax2 = fig.add_subplot(gs[0, 1])
    colors_repair = plt.cm.Pastel1(np.linspace(0, 1, len(repair_df)))
    bars = ax2.barh(repair_df['Operator'], repair_df['Selections'], color=colors_repair, edgecolor='black',
                    linewidth=1.5)
    ax2.set_xlabel('Selection Count', fontweight='bold', fontsize=10)
    ax2.set_title('Repair Operators - Selection Frequency', fontweight='bold', fontsize=11)
    ax2.grid(axis='x', alpha=0.3)

    for i, (bar, val) in enumerate(zip(bars, repair_df['Selections'])):
        ax2.text(val + 5, i, str(int(val)), va='center', fontsize=9, fontweight='bold')

    # ============= 算子总分 =============
    ax3 = fig.add_subplot(gs[0, 2])
    destroy_scores = destroy_df.sort_values('Total Score', ascending=True)
    bars = ax3.barh(destroy_scores['Operator'], destroy_scores['Total Score'],
                    color='#FF6B6B', edgecolor='darkred', linewidth=1.5, alpha=0.7)
    ax3.set_xlabel('Total Score', fontweight='bold', fontsize=10)
    ax3.set_title('Destroy Operators - Total Score', fontweight='bold', fontsize=11)
    ax3.grid(axis='x', alpha=0.3)

    for i, (bar, val) in enumerate(zip(bars, destroy_scores['Total Score'])):
        ax3.text(val + 10, i, f'{val:.0f}', va='center', fontsize=9, fontweight='bold')

    # ============= 第二行：Success Rate比较 =============
    ax4 = fig.add_subplot(gs[1, 0])
    destroy_df['Success Rate'] = 100 * (destroy_df['Best'] + destroy_df['Better']) / destroy_df['Selections']
    destroy_df_sorted = destroy_df.sort_values('Success Rate', ascending=True)
    colors = ['#2ecc71' if x > 50 else '#e74c3c' for x in destroy_df_sorted['Success Rate']]
    ax4.barh(destroy_df_sorted['Operator'], destroy_df_sorted['Success Rate'], color=colors, edgecolor='black',
             linewidth=1.5)
    ax4.axvline(x=50, color='red', linestyle='--', linewidth=2, label='50% threshold')
    ax4.set_xlabel('Success Rate (%)', fontweight='bold', fontsize=10)
    ax4.set_title('Destroy Operators - Success Rate', fontweight='bold', fontsize=11)
    ax4.set_xlim(0, 100)
    ax4.grid(axis='x', alpha=0.3)
    ax4.legend(fontsize=9)

    # ============= Repair Success Rate =============
    ax5 = fig.add_subplot(gs[1, 1])
    repair_df['Success Rate'] = 100 * (repair_df['Best'] + repair_df['Better']) / repair_df['Selections']
    repair_df_sorted = repair_df.sort_values('Success Rate', ascending=True)
    colors = ['#2ecc71' if x > 50 else '#e74c3c' for x in repair_df_sorted['Success Rate']]
    ax5.barh(repair_df_sorted['Operator'], repair_df_sorted['Success Rate'], color=colors, edgecolor='black',
             linewidth=1.5)
    ax5.axvline(x=50, color='red', linestyle='--', linewidth=2, label='50% threshold')
    ax5.set_xlabel('Success Rate (%)', fontweight='bold', fontsize=10)
    ax5.set_title('Repair Operators - Success Rate', fontweight='bold', fontsize=11)
    ax5.set_xlim(0, 100)
    ax5.grid(axis='x', alpha=0.3)
    ax5.legend(fontsize=9)

    # ============= 结果分布（堆积柱状图） =============
    ax6 = fig.add_subplot(gs[1, 2])
    destroy_df_plot = destroy_df.sort_values('Total Score', ascending=False).head(8)
    outcomes = ['Best', 'Better', 'Accepted', 'Rejected']
    x = np.arange(len(destroy_df_plot))
    width = 0.6

    bottom = np.zeros(len(destroy_df_plot))
    colors_outcomes = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']

    for i, outcome in enumerate(outcomes):
        values = destroy_df_plot[outcome].values
        ax6.bar(x, values, width, label=outcome, bottom=bottom, color=colors_outcomes[i], edgecolor='black',
                linewidth=1)
        bottom += values

    ax6.set_ylabel('Count', fontweight='bold', fontsize=10)
    ax6.set_title('Destroy Operators - Outcome Distribution', fontweight='bold', fontsize=11)
    ax6.set_xticks(x)
    ax6.set_xticklabels(destroy_df_plot['Operator'], rotation=45, ha='right', fontsize=9)
    ax6.legend(fontsize=8, loc='upper right')
    ax6.grid(axis='y', alpha=0.3)

    # ============= 第三行：平均得分 =============
    ax7 = fig.add_subplot(gs[2, 0])
    destroy_avg = destroy_df.sort_values('Avg Score', ascending=True)
    bars = ax7.barh(destroy_avg['Operator'], destroy_avg['Avg Score'],
                    color='#9B59B6', edgecolor='darkviolet', linewidth=1.5, alpha=0.7)
    ax7.set_xlabel('Average Score per Selection', fontweight='bold', fontsize=10)
    ax7.set_title('Destroy Operators - Avg Score', fontweight='bold', fontsize=11)
    ax7.grid(axis='x', alpha=0.3)

    for i, (bar, val) in enumerate(zip(bars, destroy_avg['Avg Score'])):
        ax7.text(val + 0.1, i, f'{val:.2f}', va='center', fontsize=9, fontweight='bold')

    # ============= Repair平均得分 =============
    ax8 = fig.add_subplot(gs[2, 1])
    repair_avg = repair_df.sort_values('Avg Score', ascending=True)
    bars = ax8.barh(repair_avg['Operator'], repair_avg['Avg Score'],
                    color='#1ABC9C', edgecolor='darkcyan', linewidth=1.5, alpha=0.7)
    ax8.set_xlabel('Average Score per Selection', fontweight='bold', fontsize=10)
    ax8.set_title('Repair Operators - Avg Score', fontweight='bold', fontsize=11)
    ax8.grid(axis='x', alpha=0.3)

    for i, (bar, val) in enumerate(zip(bars, repair_avg['Avg Score'])):
        ax8.text(val + 0.1, i, f'{val:.2f}', va='center', fontsize=9, fontweight='bold')

    # ============= Best解发现率 =============
    ax9 = fig.add_subplot(gs[2, 2])
    destroy_best_rate = destroy_df.sort_values('Best %', ascending=True)
    bars = ax9.barh(destroy_best_rate['Operator'], destroy_best_rate['Best %'],
                    color='#E74C3C', edgecolor='darkred', linewidth=1.5, alpha=0.8)
    ax9.set_xlabel('Best Solution Rate (%)', fontweight='bold', fontsize=10)
    ax9.set_title('Destroy Operators - Best Solution %', fontweight='bold', fontsize=11)
    ax9.grid(axis='x', alpha=0.3)

    for i, (bar, val) in enumerate(zip(bars, destroy_best_rate['Best %'])):
        ax9.text(val + 0.5, i, f'{val:.1f}%', va='center', fontsize=8, fontweight='bold')

    # ============= 第四行：迭代过程中的得分演化 =============
    ax10 = fig.add_subplot(gs[3, :2])

    # 计算滑动平均
    window_size = max(1, len(analyzer.iteration_data) // 50)  # 50个点
    iteration_nums = []
    destroy_scores_avg = defaultdict(list)

    for destroy_name in destroy_df['Operator']:
        destroy_iterations = [
            d for d in analyzer.iteration_data
            if d['destroy'] == destroy_name
        ]

        if destroy_iterations:
            scores = [d['score'] for d in destroy_iterations]
            for i in range(0, len(scores), window_size):
                window_end = min(i + window_size, len(scores))
                avg_score = np.mean(scores[i:window_end])
                destroy_scores_avg[destroy_name].append(avg_score)

    # 绘制前3个高分的destroy算子
    top_3_destroy = destroy_df.nlargest(3, 'Total Score')
    colors_line = plt.cm.Set2(np.linspace(0, 1, len(top_3_destroy)))

    for (destroy_name, color) in zip(top_3_destroy['Operator'], colors_line):
        if destroy_name in destroy_scores_avg and len(destroy_scores_avg[destroy_name]) > 0:
            ax10.plot(range(len(destroy_scores_avg[destroy_name])),
                      destroy_scores_avg[destroy_name],
                      marker='o', linewidth=2, markersize=4,
                      label=destroy_name, color=color, alpha=0.7)

    ax10.set_xlabel('Iteration Window', fontweight='bold', fontsize=10)
    ax10.set_ylabel('Average Score', fontweight='bold', fontsize=10)
    ax10.set_title('Top 3 Destroy Operators - Score Evolution Over Time', fontweight='bold', fontsize=11)
    ax10.legend(fontsize=9, loc='best')
    ax10.grid(True, alpha=0.3)

    # ============= 算子权重分布（饼图）=============
    ax11 = fig.add_subplot(gs[3, 2])

    destroy_weights, repair_weights = analyzer.get_algorithm_weights()
    destroy_names = list(destroy_weights.keys())
    destroy_weight_values = list(destroy_weights.values())

    colors_pie = plt.cm.Set3(np.linspace(0, 1, len(destroy_names)))
    wedges, texts, autotexts = ax11.pie(destroy_weight_values, labels=destroy_names,
                                        autopct='%1.1f%%', colors=colors_pie,
                                        startangle=90, textprops={'fontsize': 8})

    for autotext in autotexts:
        autotext.set_color('black')
        autotext.set_fontweight('bold')

    ax11.set_title('Destroy Operators - Adaptive Weights', fontweight='bold', fontsize=11)

    plt.savefig(f'{output_dir}/operator_performance_analysis.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Operator performance analysis saved to: {output_dir}/operator_performance_analysis.png")

    return fig


def plot_combination_analysis(analyzer, output_dir='output'):
    """
        绘制destroy-repair组合的分析图表

        Parameters:
            analyzer: OperatorAnalyzer实例
            output_dir: 输出目录
        """
    combo_df = analyzer.get_combination_statistics()

    # Check if there's data to plot
    if combo_df.empty:
        print("⚠ No combination data available. Ensure analyzer is populated with operator statistics.")
        return None

    # 只显示前15个高频组合
    combo_df_top = combo_df.nlargest(15, 'Count')

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Destroy-Repair Operator Combinations Analysis', fontsize=14, fontweight='bold')

    # ============= 组合使用频率 =============
    ax = axes[0, 0]
    colors = plt.cm.Spectral(np.linspace(0, 1, len(combo_df_top)))
    bars = ax.barh(range(len(combo_df_top)), combo_df_top['Count'], color=colors, edgecolor='black', linewidth=1)
    ax.set_yticks(range(len(combo_df_top)))
    ax.set_yticklabels(combo_df_top['Combination'], fontsize=9)
    ax.set_xlabel('Usage Count', fontweight='bold', fontsize=10)
    ax.set_title('Top 15 Combinations - Usage Frequency', fontweight='bold', fontsize=11)
    ax.grid(axis='x', alpha=0.3)

    for i, (bar, val) in enumerate(zip(bars, combo_df_top['Count'])):
        ax.text(val + 5, i, str(int(val)), va='center', fontsize=8, fontweight='bold')

    # ============= 组合成功率 =============
    ax = axes[0, 1]
    bars = ax.barh(range(len(combo_df_top)), combo_df_top['Success Rate'],
                   color='#2ecc71', edgecolor='darkgreen', linewidth=1, alpha=0.7)
    ax.set_yticks(range(len(combo_df_top)))
    ax.set_yticklabels(combo_df_top['Combination'], fontsize=9)
    ax.axvline(x=50, color='red', linestyle='--', linewidth=2, label='50% baseline')
    ax.set_xlabel('Success Rate (%)', fontweight='bold', fontsize=10)
    ax.set_title('Top 15 Combinations - Success Rate', fontweight='bold', fontsize=11)
    ax.set_xlim(0, 100)
    ax.grid(axis='x', alpha=0.3)
    ax.legend(fontsize=9)

    # ============= 结果分布堆积图 =============
    ax = axes[1, 0]
    outcomes = ['Best', 'Better', 'Accepted', 'Rejected']
    x = np.arange(len(combo_df_top))
    width = 0.6

    bottom = np.zeros(len(combo_df_top))
    colors_outcomes = ['#2ecc71', '#3498db', '#f39c12', '#e74c3c']

    for i, outcome in enumerate(outcomes):
        values = combo_df_top[outcome].values
        ax.bar(x, values, width, label=outcome, bottom=bottom,
               color=colors_outcomes[i], edgecolor='black', linewidth=0.5)
        bottom += values

    ax.set_ylabel('Count', fontweight='bold', fontsize=10)
    ax.set_title('Top 15 Combinations - Outcome Distribution', fontweight='bold', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(combo_df_top['Combination'], rotation=45, ha='right', fontsize=8)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    # ============= Destroy vs Repair性能对比 =============
    ax = axes[1, 1]

    # 创建热力图数据
    destroy_df, repair_df = analyzer.compute_statistics()

    # 只显示前5个destroy和repair
    top_destroy = destroy_df.nlargest(5, 'Total Score')['Operator'].values
    top_repair = repair_df.nlargest(5, 'Total Score')['Operator'].values

    heatmap_data = np.zeros((len(top_destroy), len(top_repair)))

    for i, destroy in enumerate(top_destroy):
        for j, repair in enumerate(top_repair):
            combo_key = f"{destroy}+{repair}"
            count = analyzer.combinations[combo_key]['count']
            heatmap_data[i, j] = count

    im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')

    ax.set_xticks(np.arange(len(top_repair)))
    ax.set_yticks(np.arange(len(top_destroy)))
    ax.set_xticklabels(top_repair, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(top_destroy, fontsize=9)

    # 添加数值标签
    for i in range(len(top_destroy)):
        for j in range(len(top_repair)):
            text = ax.text(j, i, f'{int(heatmap_data[i, j])}',
                           ha="center", va="center", color="black", fontsize=8, fontweight='bold')

    ax.set_title('Top 5 Operators - Combination Heatmap', fontweight='bold', fontsize=11)
    ax.set_xlabel('Repair Operators', fontweight='bold', fontsize=10)
    ax.set_ylabel('Destroy Operators', fontweight='bold', fontsize=10)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Usage Count', fontweight='bold', fontsize=9)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/operator_combinations_analysis.png', dpi=300, bbox_inches='tight')
    print(f"✓ Operator combinations analysis saved to: {output_dir}/operator_combinations_analysis.png")

    return fig


def generate_analysis_report(analyzer, output_dir='output'):
    """
    生成详细的分析报告文本

    Parameters:
        analyzer: OperatorAnalyzer实例
        output_dir: 输出目录
    """
    destroy_df, repair_df = analyzer.compute_statistics()
    combo_df = analyzer.get_combination_statistics()
    destroy_weights, repair_weights = analyzer.get_algorithm_weights()

    report = []
    report.append("=" * 80)
    report.append("ALNS算子性能分析报告")
    report.append("=" * 80)
    report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"总迭代次数: {len(analyzer.iteration_data)}")
    report.append("")

    # Check if we have data
    if len(destroy_df) == 0 or len(repair_df) == 0:
        report.append("\n[警告] 没有足够的迭代数据来生成完整报告")
        report.append("请确保ALNS算法已正确执行并向分析器记录了迭代信息。")
        report_text = "\n".join(report)
        return report_text

    # Define expected columns with fallback
    expected_cols = ['Operator', 'Selections', 'Best', 'Better', 'Accepted',
                     'Rejected', 'Success Rate', 'Avg Score']

    # Filter to only columns that exist
    destroy_cols = [col for col in expected_cols if col in destroy_df.columns]
    repair_cols = [col for col in expected_cols if col in repair_df.columns]

    # ============= Destroy算子统计 =============
    report.append("\n" + "=" * 80)
    report.append("1. DESTROY算子性能分析")
    report.append("=" * 80)
    report.append("")

    if len(destroy_cols) > 0:
        report.append(destroy_df[destroy_cols].to_string(index=False))
    else:
        report.append("No destroy operator data available")
        report.append(str(destroy_df))

    if len(destroy_df) > 0:
        report.append("\n关键发现:")
        report.append(
            f"  • 最高效算子: {destroy_df.iloc[0]['Operator']} (总分: {destroy_df.iloc[0]['Total Score']:.0f})")
        if 'Success Rate' in destroy_df.columns:
            report.append(
                f"  • 最高成功率: {destroy_df.loc[destroy_df['Success Rate'].idxmax()]['Operator']} ({destroy_df['Success Rate'].max():.1f}%)")
        if 'Best %' in destroy_df.columns:
            report.append(
                f"  • 最高Best率: {destroy_df.loc[destroy_df['Best %'].idxmax()]['Operator']} ({destroy_df['Best %'].max():.1f}%)")
    report.append("")

    # ============= Repair算子统计 =============
    report.append("\n" + "=" * 80)
    report.append("2. REPAIR算子性能分析")
    report.append("=" * 80)
    report.append("")

    if len(repair_cols) > 0:
        report.append(repair_df[repair_cols].to_string(index=False))
    else:
        report.append("No repair operator data available")
        report.append(str(repair_df))

    if len(repair_df) > 0:
        report.append("\n关键发现:")
        report.append(f"  • 最高效算子: {repair_df.iloc[0]['Operator']} (总分: {repair_df.iloc[0]['Total Score']:.0f})")
        if 'Success Rate' in repair_df.columns:
            report.append(
                f"  • 最高成功率: {repair_df.loc[repair_df['Success Rate'].idxmax()]['Operator']} ({repair_df['Success Rate'].max():.1f}%)")
        if 'Best %' in repair_df.columns:
            report.append(
                f"  • 最高Best率: {repair_df.loc[repair_df['Best %'].idxmax()]['Operator']} ({repair_df['Best %'].max():.1f}%)")
    report.append("")

    # ============= 自适应权重 =============
    report.append("\n" + "=" * 80)
    report.append("3. 自适应权重分析")
    report.append("=" * 80)
    report.append("\nDestroy算子权重:")
    for name, weight in sorted(destroy_weights.items(), key=lambda x: x[1], reverse=True):
        report.append(f"  {name:<30} {weight:>8.2%}")

    report.append("\nRepair算子权重:")
    for name, weight in sorted(repair_weights.items(), key=lambda x: x[1], reverse=True):
        report.append(f"  {name:<30} {weight:>8.2%}")

    report.append("")

    # ============= 组合分析 =============
    if len(combo_df) > 0:
        report.append("\n" + "=" * 80)
        report.append("4. Destroy-Repair组合分析")
        report.append("=" * 80)
        report.append("\n最佳组合 (按使用频率):")
        combo_cols = [col for col in ['Combination', 'Count', 'Success Rate'] if col in combo_df.columns]
        if len(combo_cols) > 0:
            report.append(combo_df[combo_cols].head(10).to_string(index=False))

        report.append("\n\n最佳组合 (按成功率):")
        if 'Success Rate' in combo_df.columns:
            report.append(combo_df[combo_cols].nlargest(10, 'Success Rate').to_string(index=False))

    report.append("")

    # ============= 算法效率分析 =============
    report.append("\n" + "=" * 80)
    report.append("5. 算法效率分析")
    report.append("=" * 80)

    total_iterations = len(analyzer.iteration_data)
    if total_iterations > 0:
        best_count = sum(1 for d in analyzer.iteration_data if d.get('outcome') == 'BEST')
        better_count = sum(1 for d in analyzer.iteration_data if d.get('outcome') == 'BETTER')
        accepted_count = sum(1 for d in analyzer.iteration_data if d.get('outcome') == 'ACCEPTED')
        rejected_count = sum(1 for d in analyzer.iteration_data if d.get('outcome') == 'REJECTED')

        report.append(f"\n整体统计:")
        report.append(f"  总迭代次数:           {total_iterations:>10}")
        report.append(f"  BEST解:              {best_count:>10} ({100 * best_count / total_iterations:>6.2f}%)")
        report.append(f"  BETTER解:            {better_count:>10} ({100 * better_count / total_iterations:>6.2f}%)")
        report.append(f"  ACCEPTED解:          {accepted_count:>10} ({100 * accepted_count / total_iterations:>6.2f}%)")
        report.append(f"  REJECTED解:          {rejected_count:>10} ({100 * rejected_count / total_iterations:>6.2f}%)")

        success_count = best_count + better_count + accepted_count
        report.append(f"  总成功率:             {100 * success_count / total_iterations:>6.2f}%")
    else:
        report.append("\n[警告] 没有迭代数据记录")

    report.append("")

    # ============= 建议 =============
    report.append("\n" + "=" * 80)
    report.append("6. 算法改进建议")
    report.append("=" * 80)

    if len(destroy_df) > 0 and len(repair_df) > 0:
        # 找出表现不佳的算子
        weak_destroy = destroy_df[
            destroy_df['Success Rate'] < 30] if 'Success Rate' in destroy_df.columns else destroy_df.iloc[0:0]
        weak_repair = repair_df[
            repair_df['Success Rate'] < 30] if 'Success Rate' in repair_df.columns else repair_df.iloc[0:0]

        if len(weak_destroy) > 0:
            report.append(f"\n表现不佳的Destroy算子 (成功率 < 30%):")
            for _, row in weak_destroy.iterrows():
                report.append(
                    f"  • {row['Operator']}: 成功率 {row['Success Rate']:.1f}% (仅{int(row['Selections'])}次使用)")

        if len(weak_repair) > 0:
            report.append(f"\n表现不佳的Repair算子 (成功率 < 30%):")
            for _, row in weak_repair.iterrows():
                report.append(
                    f"  • {row['Operator']}: 成功率 {row['Success Rate']:.1f}% (仅{int(row['Selections'])}次使用)")

    report.append("\n建议:")
    report.append("  1. 优先选择高成功率的算子组合进行下一步优化")
    report.append("  2. 重点关注表现最佳的算子组合")
    report.append("  3. 考虑调整弱性能算子的参数或改进实现")
    report.append("  4. 通过ALNS的自适应学习，高效算子的权重会自动增加")
    report.append("")

    report_text = "\n".join(report)

    # 保存报告
    with open(f'{output_dir}/operator_analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"✓ Analysis report saved to: {output_dir}/operator_analysis_report.txt")

    return report_text