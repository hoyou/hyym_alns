"""
批量生成 CVRP 测试实例
改编自 genXML100Test.sh
"""

import subprocess
import sys


def generate_instance(n, depot_pos, cust_pos, demand_type, avg_route_size, instance_id, rand_seed):
    """
    生成单个CVRP实例

    参数说明:
    n: 客户数量
    depot_pos: 配送中心位置 (1=随机, 2=居中, 3=角落)
    cust_pos: 客户分布 (1=随机, 2=聚类, 3=随机聚类混合)
    demand_type: 需求分布类型 (1-7)
    avg_route_size: 平均路线长度 (1=极短, 2=短, 3=中, 4=长, 5=极长, 6=超长)
    instance_id: 实例编号
    rand_seed: 随机种子
    """
    cmd = [
        'python', 'generator.py',
        str(n),
        str(depot_pos),
        str(cust_pos),
        str(demand_type),
        str(avg_route_size),
        str(instance_id),
        str(rand_seed)
    ]

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"✓ 生成实例 {instance_id} (种子={rand_seed})")
        if result.stdout:
            print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"✗ 生成实例 {instance_id} 失败: {e}")
        if e.stderr:
            print(e.stderr)


def main():
    """
    生成测试实例
    可根据需要修改参数范围
    """
    # 客户数量
    n = 3000

    # 示例：生成一个测试实例
    # 参数: 100客户, 随机配送中心, 随机分布, 单位需求, 极短路线, 编号2, 种子2
    print("开始生成测试实例...")
    generate_instance(
        n=n,
        depot_pos=1,
        cust_pos=1,
        demand_type=1,
        avg_route_size=1,
        instance_id=2,
        rand_seed=2
    )

    # 如果想生成多个实例，可以使用循环
    # 例如：生成编号1-5的实例
    # for instance_id in range(1, 6):
    #     generate_instance(
    #         n=100,
    #         depot_pos=1,
    #         cust_pos=1,
    #         demand_type=1,
    #         avg_route_size=1,
    #         instance_id=instance_id,
    #         rand_seed=instance_id
    #     )

    print("✓ 所有实例生成完成!")


if __name__ == "__main__":
    main()