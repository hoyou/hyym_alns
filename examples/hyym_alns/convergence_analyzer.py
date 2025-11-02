"""
ALNS收敛性分析模块
用于分析不同迭代次数下的收敛性能
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
import sys
from alns import ALNS
from alns.select import RouletteWheel
from alns.stop import MaxIterations
import numpy.random as rnd

from cvrp_state import CvrpState
from operators import random_removal, string_removal, greedy_repair
from acceptance_criteria import AcceptanceCriteriaFactory
from two_stage_router_plan import TwoStageALNSRouter


class ConvergenceAnalyzer:
    """ALNS收敛性分析工具"""

    def __init__(self, data, destroy_ops, repair_ops, seed=1234):
        """
        初始化收敛分析器

        Parameters:
            data: 问题数据
            destroy_ops: 销毁操作符列表
            repair_ops: 修复操作符列表
            seed: 随机种子
        """
        self.data = data
        self.destroy_ops = destroy_ops
        self.repair_ops = repair_ops
        self.seed = seed
        self.rng = rnd.default_rng(seed)

    def analyze_convergence(self, stage1_clusters, stage2_clusters,
                            iteration_numbers=[10, 20, 50, 100, 200, 500],
                            acceptance_criterion='record_to_record',
                            num_runs=2, verbose=True):
        """
        分析不同迭代次数下的收敛性能

        Parameters:
            stage1_clusters: 第一阶段聚簇
            stage2_clusters: 第二阶段聚簇
            iteration_numbers: 要测试的迭代次数列表
            acceptance_criterion: 接纳准则
            num_runs: 每个配置重复运行次数
            verbose: 是否打印详细信息

        Returns:
            convergence_data: 收敛数据字典
        """
        convergence_data = {}

        for num_iter in iteration_numbers:
            if verbose:
                print(f"\n{'=' * 70}")
                print(f"Testing with {num_iter} iterations")
                print(f"{'=' * 70}")

            iteration_results = []

            for run_id in range(1, num_runs + 1):
                if verbose and num_runs > 1:
                    print(f"  Run {run_id}/{num_runs} with {num_iter} iterations...", end='', flush=True)

                start_run = time.time()

                router = TwoStageALNSRouter(
                    self.data, self.destroy_ops, self.repair_ops,
                    seed=self.seed + run_id * 100
                )

                # 运行二阶段优化
                final_routes, routing_info = router.run(
                    stage1_clusters=stage1_clusters,
                    stage2_clusters=stage2_clusters,
                    dbscan_noise=None,
                    num_iterations_stage2=num_iter,
                    acceptance_criterion=acceptance_criterion,
                    verbose=False
                )

                run_time = time.time() - start_run

                # 计算最终成本
                if final_routes:
                    final_state = CvrpState(final_routes, data=self.data)
                    final_cost = final_state.objective()
                else:
                    final_cost = float('inf')

                # 提取收敛统计数据
                stage2_solutions = routing_info.get('stage2_solutions', {})
                cluster_objectives = []

                for cluster_id, result in stage2_solutions.items():
                    if hasattr(result, 'statistics'):
                        stats = result.statistics
                        if hasattr(stats, 'objectives'):
                            cluster_objectives.extend(stats.objectives)

                iteration_results.append({
                    'run_id': run_id,
                    'final_cost': final_cost,
                    'run_time': run_time,
                    'cluster_objectives': cluster_objectives,
                    'routing_info': routing_info
                })

                if verbose and num_runs > 1:
                    print(f" done ({run_time:.2f}s, cost: {final_cost:.2f})")

            # 合并同一迭代次数的多次运行结果
            final_costs = [r['final_cost'] for r in iteration_results if r['final_cost'] != float('inf')]

            convergence_data[num_iter] = {
                'results': iteration_results,
                'avg_final_cost': np.mean(final_costs) if final_costs else 0,
                'std_final_cost': np.std(final_costs) if len(final_costs) > 1 else 0,
                'min_final_cost': min(final_costs) if final_costs else 0,
                'max_final_cost': max(final_costs) if final_costs else 0,
                'avg_run_time': np.mean([r['run_time'] for r in iteration_results])
            }

            if verbose:
                print(f"  Average cost: {convergence_data[num_iter]['avg_final_cost']:.2f} "
                      f"(±{convergence_data[num_iter]['std_final_cost']:.2f})")
                print(f"  Average time: {convergence_data[num_iter]['avg_run_time']:.2f}s")

        return convergence_data


def plot_convergence_curves(convergence_data, output_dir='output'):
    """
    绘制详细的收敛曲线分析图

    Parameters:
        convergence_data: 收敛数据
        output_dir: 输出目录
    """
    iteration_counts = sorted(convergence_data.keys())
    avg_costs = [convergence_data[n]['avg_final_cost'] for n in iteration_counts]
    std_costs = [convergence_data[n]['std_final_cost'] for n in iteration_counts]
    avg_times = [convergence_data[n]['avg_run_time'] for n in iteration_counts]

    # 创建多子图
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.35)

    # ============= 第一行 =============
    # 1. 迭代次数 vs 最终成本
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax1.errorbar(iteration_counts, avg_costs, yerr=std_costs,
                 marker='o', linewidth=2.5, markersize=8, capsize=5, capthick=2,
                 color='#2E86AB', ecolor='#A23B72', label='Average ± Std')
    ax1.fill_between(iteration_counts,
                     np.array(avg_costs) - np.array(std_costs),
                     np.array(avg_costs) + np.array(std_costs),
                     alpha=0.2, color='#2E86AB')
    ax1.set_xlabel('Number of Iterations', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Final Cost', fontsize=11, fontweight='bold')
    ax1.set_title('ALNS Final Cost vs Iterations', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log')
    ax1.legend(fontsize=10)

    # 2. 计算时间
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.plot(iteration_counts, avg_times, 's-', linewidth=2.5, markersize=8, color='#F18F01')
    ax2.set_xlabel('Number of Iterations', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Average Runtime (s)', fontsize=11, fontweight='bold')
    ax2.set_title('Computation Time', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log')

    # ============= 第二行 =============
    # 3. 改进百分比对比
    ax3 = fig.add_subplot(gs[1, 0])
    if len(avg_costs) > 0:
        max_cost = max(avg_costs)
        min_cost = min(avg_costs)
        if max_cost > min_cost:
            improvement_pct = [(max_cost - c) / max_cost * 100 for c in avg_costs]
        else:
            improvement_pct = [0] * len(avg_costs)

        bars = ax3.bar(range(len(iteration_counts)), improvement_pct,
                       color='#06A77D', edgecolor='#004D2E', linewidth=2)
        ax3.set_xticks(range(len(iteration_counts)))
        ax3.set_xticklabels([str(n) for n in iteration_counts], rotation=45, fontsize=9)
        ax3.set_ylabel('Improvement (%)', fontsize=11, fontweight='bold')
        ax3.set_title('Improvement from Worst', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y')

        # 在柱子上显示百分比值
        for bar, pct in zip(bars, improvement_pct):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, height + 1,
                     f'{pct:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 4. 成本改进曲线
    ax4 = fig.add_subplot(gs[1, 1])
    if len(avg_costs) > 1:
        baseline_cost = avg_costs[0]
        cost_reduction = [baseline_cost - c for c in avg_costs]
        ax4.plot(iteration_counts, cost_reduction, 'o-', linewidth=2.5, markersize=8, color='#D62246')
        ax4.fill_between(iteration_counts, 0, cost_reduction, alpha=0.2, color='#D62246')
        ax4.set_xlabel('Number of Iterations', fontsize=11, fontweight='bold')
        ax4.set_ylabel('Total Cost Reduction', fontsize=11, fontweight='bold')
        ax4.set_title('Cumulative Improvement', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        ax4.set_xscale('log')

    # 5. 迭代效率 (成本改进/迭代数)
    ax5 = fig.add_subplot(gs[1, 2])
    if len(avg_costs) > 0:
        max_cost = max(avg_costs)
        efficiency = [(max_cost - c) / n for n, c in zip(iteration_counts, avg_costs)]
        ax5.plot(iteration_counts, efficiency, '^-', linewidth=2.5, markersize=8, color='#9B59B6')
        ax5.set_xlabel('Number of Iterations', fontsize=11, fontweight='bold')
        ax5.set_ylabel('Cost Reduction/Iteration', fontsize=11, fontweight='bold')
        ax5.set_title('Iteration Efficiency', fontsize=12, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        ax5.set_xscale('log')

    # ============= 第三行：收敛曲线对比 =============
    ax6 = fig.add_subplot(gs[2, :])
    colors = plt.cm.viridis(np.linspace(0, 1, len(iteration_counts)))

    max_objectives_length = 0
    for num_iter, color in zip(iteration_counts, colors):
        data_point = convergence_data[num_iter]['results'][0] if convergence_data[num_iter]['results'] else None
        if data_point and data_point['cluster_objectives']:
            objectives = data_point['cluster_objectives']
            max_objectives_length = max(max_objectives_length, len(objectives))

    # 根据最大长度绘制曲线
    for num_iter, color in zip(iteration_counts, colors):
        data_point = convergence_data[num_iter]['results'][0] if convergence_data[num_iter]['results'] else None
        if data_point and data_point['cluster_objectives']:
            objectives = data_point['cluster_objectives']
            x_points = list(range(1, len(objectives) + 1))
            # 为了对齐，使用相对位置
            ax6.plot(x_points, objectives, label=f'{num_iter} iters',
                     color=color, linewidth=2, alpha=0.8, marker='.')

    ax6.set_xlabel('Iteration (within clusters)', fontsize=11, fontweight='bold')
    ax6.set_ylabel('Objective Value', fontsize=11, fontweight='bold')
    ax6.set_title('Stage 2 ALNS Convergence Curves - First Run Comparison', fontsize=12, fontweight='bold')
    ax6.legend(fontsize=10, loc='best', ncol=3)
    ax6.grid(True, alpha=0.3)

    plt.savefig(f'{output_dir}/convergence_analysis_detailed.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Detailed convergence analysis saved to: {output_dir}/convergence_analysis_detailed.png")

    return fig


def plot_convergence_summary(convergence_data, output_dir='output'):
    """
    绘制收敛性汇总报告

    Parameters:
        convergence_data: 收敛数据
        output_dir: 输出目录
    """
    iteration_counts = sorted(convergence_data.keys())
    avg_costs = [convergence_data[n]['avg_final_cost'] for n in iteration_counts]
    min_costs = [convergence_data[n]['min_final_cost'] for n in iteration_counts]
    max_costs = [convergence_data[n]['max_final_cost'] for n in iteration_counts]

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle('ALNS Convergence Analysis - Summary Report', fontsize=16, fontweight='bold', y=0.995)

    # ============= 左上：成本趋势 =============
    ax = axes[0, 0]
    ax.plot(iteration_counts, avg_costs, 'o-', linewidth=2.5, markersize=8, color='#2E86AB', label='Average')
    ax.fill_between(iteration_counts, min_costs, max_costs, alpha=0.2, color='#2E86AB', label='Min-Max Range')
    ax.plot(iteration_counts, min_costs, '--', linewidth=1.5, color='#06A77D', alpha=0.7, label='Best')
    ax.plot(iteration_counts, max_costs, '--', linewidth=1.5, color='#D62246', alpha=0.7, label='Worst')
    ax.set_xlabel('Number of Iterations', fontweight='bold', fontsize=11)
    ax.set_ylabel('Average Final Cost', fontweight='bold', fontsize=11)
    ax.set_title('Cost Trend (Multiple Runs)', fontweight='bold', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')
    ax.legend(fontsize=9, loc='best')

    # ============= 右上：相对改进 =============
    ax = axes[0, 1]
    max_cost = max(avg_costs)
    min_cost = min(avg_costs)
    if max_cost > min_cost:
        relative_improvement = [(max_cost - c) / (max_cost - min_cost) * 100 for c in avg_costs]
    else:
        relative_improvement = [0] * len(avg_costs)

    bars = ax.barh(range(len(iteration_counts)), relative_improvement,
                   color='#A23B72', edgecolor='#5C1548', linewidth=2)
    ax.set_yticks(range(len(iteration_counts)))
    ax.set_yticklabels([f'{n} iters' for n in iteration_counts], fontsize=10)
    ax.set_xlabel('Relative Improvement (%)', fontweight='bold', fontsize=11)
    ax.set_title('Relative Improvement from Worst', fontweight='bold', fontsize=12)
    ax.set_xlim(0, 105)

    for i, (bar, val) in enumerate(zip(bars, relative_improvement)):
        ax.text(val + 1, i, f'{val:.1f}%', va='center', fontsize=9, fontweight='bold')

    # ============= 左下：收益递减分析 =============
    ax = axes[1, 0]
    if len(avg_costs) > 1:
        baseline_cost = avg_costs[0]
        improvement_absolute = [baseline_cost - c for c in avg_costs]

        ax.plot(iteration_counts, improvement_absolute, 's-', linewidth=2.5, markersize=8,
                color='#F18F01', label='Absolute Improvement')
        ax.fill_between(iteration_counts, 0, improvement_absolute, alpha=0.2, color='#F18F01')
        ax.set_xlabel('Number of Iterations', fontweight='bold', fontsize=11)
        ax.set_ylabel('Total Cost Reduction', fontweight='bold', fontsize=11)
        ax.set_title('Diminishing Returns Analysis', fontweight='bold', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_xscale('log')
        ax.legend(fontsize=9)

    # ============= 右下：统计表格 =============
    ax = axes[1, 1]
    ax.axis('off')

    table_data = []
    table_data.append(['Iterations', 'Avg Cost', 'Best', 'Worst', 'Improvement %'])

    for idx, num_iter in enumerate(iteration_counts):
        avg_cost = avg_costs[idx]
        min_cost = min_costs[idx]
        max_cost_val = max_costs[idx]
        improvement = (max_cost - avg_cost) / max_cost * 100 if max_cost > 0 else 0

        table_data.append([
            f'{num_iter:,}',
            f'{avg_cost:.2f}',
            f'{min_cost:.2f}',
            f'{max_cost_val:.2f}',
            f'{improvement:.2f}%'
        ])

    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.18, 0.18, 0.18, 0.18, 0.22])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.2)

    # 美化表格
    for i in range(len(table_data[0])):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white', fontsize=11)

    for i in range(1, len(table_data)):
        color = '#f0f0f0' if i % 2 == 0 else 'white'
        for j in range(len(table_data[0])):
            table[(i, j)].set_facecolor(color)
            table[(i, j)].set_text_props(fontsize=10)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/convergence_summary.png', dpi=300, bbox_inches='tight')
    print(f"✓ Convergence summary saved to: {output_dir}/convergence_summary.png")

    return fig


def print_convergence_report(convergence_data):
    """
    打印收敛性分析报告

    Parameters:
        convergence_data: 收敛数据
    """
    print("\n" + "=" * 70)
    print("ALNS CONVERGENCE ANALYSIS REPORT")
    print("=" * 70)

    iteration_counts = sorted(convergence_data.keys())

    print(f"\n{'Iterations':<12} {'Avg Cost':<12} {'Std Cost':<12} {'Min Cost':<12} {'Max Cost':<12} {'Time (s)':<10}")
    print("-" * 70)

    for num_iter in iteration_counts:
        data = convergence_data[num_iter]
        print(f"{num_iter:<12} {data['avg_final_cost']:<12.2f} {data['std_final_cost']:<12.2f} "
              f"{data['min_final_cost']:<12.2f} {data['max_final_cost']:<12.2f} {data['avg_run_time']:<10.2f}")

    # 计算改进统计
    avg_costs = [convergence_data[n]['avg_final_cost'] for n in iteration_counts]
    max_cost = max(avg_costs)
    min_cost = min(avg_costs)

    print("\n" + "-" * 70)
    print(f"Maximum cost (worst): {max_cost:.2f}")
    print(f"Minimum cost (best):  {min_cost:.2f}")
    print(f"Total improvement:    {max_cost - min_cost:.2f} ({(max_cost - min_cost) / max_cost * 100:.2f}%)")
    print(f"Iterations range:     {iteration_counts[0]} → {iteration_counts[-1]}")
    print("=" * 70 + "\n")