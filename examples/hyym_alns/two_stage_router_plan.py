"""
Two-stage ALNS routing optimization module
Stage 1: Dijkstra for inter-cluster routes (main depot through cluster centers)
Stage 2: ALNS with reset edge weights for intra-cluster routes (within each cluster)
"""

import time
import numpy as np
from alns import ALNS
from alns.select import RouletteWheel
from alns.stop import MaxIterations
import numpy.random as rnd

from cvrp_state import CvrpState
from examples.hyym_alns import operator_analyzer
from operators import random_removal, string_removal, greedy_repair
from acceptance_criteria import AcceptanceCriteriaFactory


class TwoStageALNSRouter:
    """Two-stage ALNS routing optimizer"""

    def __init__(self, data, destroy_ops, repair_ops, seed=1234):
        """
        Initialize two-stage ALNS router

        Parameters:
            data: problem data
            destroy_ops: list of destroy operators
            repair_ops: list of repair operators
            seed: random seed
        """
        self.data = data
        self.destroy_ops = destroy_ops
        self.repair_ops = repair_ops
        self.rng = rnd.default_rng(seed)
        self.depot_coord = data["node_coord"][0]
        self.customer_coords = {i: data["node_coord"][i] for i in range(1, data["dimension"])}
        self.demands = data["demand"]
        self.capacity = data["capacity"]

    def _euclidean_distance(self, coord1, coord2):
        """Calculate Euclidean distance between two coordinates"""
        return np.sqrt((coord1[0] - coord2[0])**2 + (coord1[1] - coord2[1])**2)

    def run(self, stage1_clusters, stage2_clusters, dbscan_noise=None,
            num_iterations_stage2=100, acceptance_criterion='record_to_record',
            verbose=True, operator_analyzer=None):  # Add this parameter
        """
        Run two-stage ALNS optimization

        Parameters:
            stage1_clusters: stage 1 clustering {stage1_id: [customer_ids]}
            stage2_clusters: stage 2 clustering {(stage1_id, stage2_id): [customer_ids]}
            dbscan_noise: DBSCAN noise points list
            num_iterations_stage1: iterations for stage 1
            num_iterations_stage2: iterations for stage 2
            acceptance_criterion: acceptance criterion type
            verbose: print detailed output

        Returns:
            final_routes: optimized route list
            routing_info: optimization information
        """
        routing_info = {
            'stage1_centers': {},
            'stage1_initial_cost': 0,
            'stage1_optimized_cost': 0,
            'stage1_solution': None,
            'stage1_routes': [],
            'stage2_solutions': {},
            'stage2_routes': [],
            'noise_routes': [],
            'total_time': 0
        }

        total_start = time.time()

        if verbose:
            print("\n" + "=" * 70)
            print("TWO-STAGE ALNS ROUTING OPTIMIZATION")
            print("=" * 70)

        # Compute stage 1 cluster centers
        stage1_centers = self._compute_cluster_centers(stage1_clusters)
        routing_info['stage1_centers'] = stage1_centers

        # Stage 1: Path planning for cluster centers (no optimization, no customer assignment)
        if verbose:
            print("\nSTAGE 1: Path planning for cluster centers")
            print(f"  Number of clusters: {len(stage1_clusters)}")

        stage1_routes = self._generate_stage1_path_planning(
            stage1_clusters, stage1_centers, verbose
        )
        routing_info['stage1_routes'] = stage1_routes

        # Stage 2: ALNS optimization for intra-cluster routes with reset depot
        if verbose:
            print("\nSTAGE 2: ALNS intra-cluster routing with reset depot")

        stage2_routes = self._optimize_stage2_with_alns(
            stage1_clusters, stage2_clusters, stage1_centers,
            num_iterations_stage2, acceptance_criterion,
            routing_info, verbose,operator_analyzer
        )
        routing_info['stage2_routes'] = stage2_routes

        # Handle noise points
        if dbscan_noise:
            if verbose:
                print(f"\nProcessing {len(dbscan_noise)} DBSCAN noise points")

            noise_routes = self._plan_greedy_routes(
                dbscan_noise, self.depot_coord
            )
            routing_info['noise_routes'] = noise_routes
        else:
            noise_routes = []

        # Combine all routes
        final_routes = stage1_routes + stage2_routes + noise_routes

        routing_info['total_time'] = time.time() - total_start

        if verbose:
            self._print_summary(final_routes, routing_info)

        return final_routes, routing_info

    def _compute_cluster_centers(self, stage1_clusters):
        """Compute geometric centers of stage 1 clusters"""
        centers = {}
        for stage1_id, customers in stage1_clusters.items():
            coords = np.array([self.customer_coords[c] for c in customers])
            centers[stage1_id] = tuple(np.mean(coords, axis=0))
        return centers

    def _generate_stage1_path_planning(self, stage1_clusters, stage1_centers, verbose):
        """
        Stage 1: Path planning for cluster centers
        Generates a single route that visits all cluster centers
        Returns: One route visiting all cluster centers [center_ids...]
        """
        if verbose:
            print("  Generating path planning from depot to cluster centers...")

        centers_list = list(stage1_centers.keys())

        # Calculate optimal visiting order using greedy nearest neighbor
        unvisited = set(centers_list)
        total_distance = 0
        current_coord = self.depot_coord
        route_sequence = [0]  # depot
        current_route = []    # customer-free route

        while unvisited:
            best_center = None
            best_distance = float('inf')

            for center_id in unvisited:
                center_coord = stage1_centers[center_id]
                distance = self._euclidean_distance(current_coord, center_coord)

                if distance < best_distance:
                    best_distance = distance
                    best_center = center_id

            if best_center is None:
                break

            total_distance += best_distance
            current_coord = stage1_centers[best_center]
            route_sequence.append(best_center)
            current_route.append(best_center)  # Add to stage 1 route
            unvisited.remove(best_center)

        # Return to depot
        return_distance = self._euclidean_distance(current_coord, self.depot_coord)
        total_distance += return_distance
        route_sequence.append(0)  # back to depot

        if verbose:
            print(f"  Stage 1 routing sequence: {route_sequence}")
            print(f"  Total Stage 1 distance: {total_distance:.2f}")
            print(f"  Stage 1 structure: Depot → {' → '.join(map(str, current_route))} → Depot")
            print(f"  (No customers in Stage 1, all will be routed in Stage 2)")

        # Return Stage 1 route as a single path (without customers, only cluster centers for reference)
        # This represents the "backbone" of the solution
        return [current_route]  # Return as single route with cluster center IDs

    def _optimize_stage2_with_alns(self, stage1_clusters, stage2_clusters, stage1_centers,
                                    num_iterations, acceptance_criterion, routing_info, verbose,
                                    operator_analyzer=None):
        """
        Stage 2: ALNS optimization for intra-cluster routes
        Reset depot to each stage 1 cluster center k
        For each cluster k, reset edge weights based on stage 2 DBSCAN clustering M
        """
        all_stage2_routes = []

        for stage1_id in sorted(stage1_clusters.keys()):
            # Get all customers in this stage 1 cluster
            stage1_customers = stage1_clusters[stage1_id]

            if not stage1_customers:
                continue

            # Reset depot to this cluster center (k)
            cluster_center = stage1_centers[stage1_id]

            if verbose:
                print(f"\n  Cluster {stage1_id} (local depot k: {cluster_center}):")
                print(f"    Total customers: {len(stage1_customers)}")

            # Get stage 2 sub-clusters (DBSCAN result M) for this cluster
            stage2_sub_clusters = {
                stage2_id: customers
                for (s1_id, stage2_id), customers in stage2_clusters.items()
                if s1_id == stage1_id
            }

            if stage2_sub_clusters:
                if verbose:
                    print(f"    Stage 2 sub-clusters: {len(stage2_sub_clusters)}")

                # Generate initial solution using nearest neighbor
                initial_routes = self._generate_initial_routes_with_reset_depot(
                    stage2_sub_clusters, cluster_center
                )

                # Create CVRP state with reset depot
                initial_state = CvrpState(initial_routes, data=self.data)
                initial_cost = initial_state.objective()

                if verbose:
                    print(f"    Initial cost: {initial_cost:.2f}")

                # Run ALNS for this cluster
                result = self._run_alns_for_cluster(
                    initial_state, num_iterations, acceptance_criterion,
                    stage_name=f"Stage2-Cluster{stage1_id}", verbose=verbose,
                    operator_analyzer=operator_analyzer
                )

                cluster_routes = result.best_state.routes
                all_stage2_routes.extend(cluster_routes)
                routing_info['stage2_solutions'][stage1_id] = result

                if verbose:
                    improvement = 100 * (initial_cost - result.best_state.objective()) / initial_cost
                    print(f"    Optimized cost: {result.best_state.objective():.2f}")
                    print(f"    Improvement: {improvement:.2f}%")
            else:
                # No stage 2 sub-clustering, generate initial routes directly
                initial_routes = self._nearest_neighbor_for_cluster(
                    stage1_customers, cluster_center
                )
                all_stage2_routes.extend(initial_routes)

                if verbose:
                    print(f"    Routes generated (no ALNS): {len(initial_routes)}")

        if verbose:
            if all_stage2_routes:
                stage2_state = CvrpState(all_stage2_routes, data=self.data)
                stage2_cost = stage2_state.objective()
                print(f"\n  Stage 2 total routes: {len(all_stage2_routes)}")
                print(f"  Stage 2 solution cost: {stage2_cost:.2f}")
                print(f"  Total customers routed: {sum(len(route) for route in all_stage2_routes)}")

        return all_stage2_routes


    def _generate_initial_routes_with_reset_depot(self, stage2_sub_clusters, cluster_center):
        """
        Generate initial routes for stage 2 with reset depot at cluster center k
        Uses stage 2 DBSCAN clustering M to guide route generation
        """
        routes = []

        for stage2_id in sorted(stage2_sub_clusters.keys()):
            customers = stage2_sub_clusters[stage2_id]
            if not customers:
                continue

            # Generate routes for this sub-cluster using nearest neighbor with reset depot
            sub_cluster_routes = self._nearest_neighbor_for_cluster(
                customers, cluster_center
            )
            routes.extend(sub_cluster_routes)

        return routes

    def _nearest_neighbor_for_cluster(self, cluster_customers, depot_coord):
        """
        Generate routes for a cluster using nearest neighbor algorithm
        depot_coord is the reset cluster center (stage 1 center k or main depot)

        Parameters:
            cluster_customers: list of customer IDs in cluster
            depot_coord: depot coordinate (cluster center or main depot)

        Returns:
            routes: list of routes
        """
        routes = []
        unvisited = set(cluster_customers)

        while unvisited:
            route = []
            route_demand = 0
            current_coord = depot_coord

            while unvisited:
                nearest = None
                min_distance = float('inf')

                for customer in unvisited:
                    dist = self._euclidean_distance(current_coord, self.customer_coords[customer])
                    if dist < min_distance:
                        min_distance = dist
                        nearest = customer

                if nearest is None:
                    break

                if route_demand + self.demands[nearest] > self.capacity:
                    break

                route.append(nearest)
                unvisited.remove(nearest)
                route_demand += self.demands[nearest]
                current_coord = self.customer_coords[nearest]

            if route:
                routes.append(route)

        return routes

    def _plan_greedy_routes(self, customers, depot_coord):
        """Generate greedy routes using nearest neighbor"""
        routes = []
        unvisited = set(customers)

        while unvisited:
            route = []
            route_demand = 0
            current_coord = depot_coord

            while unvisited:
                # Find nearest customer
                unvisited_list = list(unvisited)
                customer_coords_array = np.array(
                    [self.customer_coords[c] for c in unvisited_list]
                )
                distances = np.linalg.norm(
                    customer_coords_array - np.array(current_coord), axis=1
                )

                nearest_idx = np.argmin(distances)
                nearest = unvisited_list[nearest_idx]

                if route_demand + self.demands[nearest] > self.capacity:
                    break

                route.append(nearest)
                unvisited.remove(nearest)
                route_demand += self.demands[nearest]
                current_coord = self.customer_coords[nearest]

            if route:
                routes.append(route)

        return routes

    def _run_alns_for_cluster(self, initial_state, num_iterations, acceptance_criterion,
                              stage_name="Stage", verbose=False,operator_analyzer=None):
        """Run ALNS for a specific cluster with reset depot"""

        alns = ALNS(self.rng)

        # 添加多种destroy和repair算子以发挥ALNS的自适应优势
        from operators import (
            random_removal, string_removal,
            time_window_violation_removal, demand_based_removal,
            cluster_based_removal, mixed_removal,
            greedy_repair, time_window_aware_repair,
            demand_driven_repair, hybrid_repair, sequential_repair
        )

        # 添加destroy算子
        alns.add_destroy_operator(random_removal, "random_removal")
        alns.add_destroy_operator(string_removal, "string_removal")
        alns.add_destroy_operator(time_window_violation_removal, "time_window_removal")
        alns.add_destroy_operator(demand_based_removal, "demand_removal")
        alns.add_destroy_operator(cluster_based_removal, "cluster_removal")
        alns.add_destroy_operator(mixed_removal, "mixed_removal")

        # 添加repair算子
        alns.add_repair_operator(greedy_repair, "greedy_repair")
        alns.add_repair_operator(time_window_aware_repair, "time_window_repair")
        alns.add_repair_operator(demand_driven_repair, "demand_repair")
        alns.add_repair_operator(hybrid_repair, "hybrid_repair")
        alns.add_repair_operator(sequential_repair, "sequential_repair")

        # Configure operators

        # Configure operators with improved weight configuration
        # Updated scores to better explore all operators:
        # - BEST: 8 (new global best solution)
        # - BETTER: 4 (better than current)
        # - ACCEPT: 2 (accepted but not improving)
        # - REJECT: 1 (rejected, but allow some exploration)
        # This provides better balance to explore all operators initially

        # select = RouletteWheel([25, 5, 1, 0], 0.8, 1, 1)
        #
        select = RouletteWheel(
            scores=[8, 4, 2, 1],  # More balanced weights
            decay=0.75,            # Slightly faster decay to allow diversity
            num_destroy=6,         # Number of destroy operators
            num_repair=5           # Number of repair operators
        )

        accept = AcceptanceCriteriaFactory.create(
            acceptance_criterion,
            initial_state.objective(),
            num_iterations
        )
        stop = MaxIterations(num_iterations)

        if verbose:
            print(f"    Running ALNS with {num_iterations} iterations")

        # Run ALNS
        start_time = time.time()
        result = alns.iterate(initial_state, select, accept, stop, data=self.data)
        elapsed = time.time() - start_time

        if verbose:
            print(f"    ALNS time: {elapsed:.2f}s")

        # NEW CODE: Collect operator statistics if analyzer is provided
        if operator_analyzer is not None:
            # Map ALNS Outcome enum to outcome strings
            from alns.Outcome import Outcome
            outcome_map = {
                Outcome.BEST: 'BEST',
                Outcome.BETTER: 'BETTER',
                Outcome.ACCEPT: 'ACCEPTED',
                Outcome.REJECT: 'REJECTED'
            }
            # Get statistics from ALNS result
            alns_statistics = result.statistics

            # 获取destroy和repair算子列表
            destroy_operator_names = list(alns_statistics.destroy_operator_counts.keys())
            repair_operator_names = list(alns_statistics.repair_operator_counts.keys())

            # Extract destroy operator statistics
            total_destroy_counts = {}
            for destroy_name, outcome_counts in alns_statistics.destroy_operator_counts.items():
                total_destroy_counts[destroy_name] = sum(outcome_counts)

            for destroy_name, outcome_counts in alns_statistics.destroy_operator_counts.items():
                for outcome_idx, count in enumerate(outcome_counts):
                    outcome_values = list(Outcome)
                    if outcome_idx < len(outcome_values):
                        outcome_enum = outcome_values[outcome_idx]
                        outcome_str = outcome_map.get(outcome_enum, 'REJECTED')

                        for _ in range(count):
                            # 对destroy算子进行记录，repair_name设为最常用的repair算子或平均分配
                            # 或者使用'(Combined)'表示这是综合统计
                            operator_analyzer.record_iteration(
                                destroy_name=destroy_name,
                                repair_name='(All Repairs)',  # 表示这是destroy算子的综合统计
                                outcome=outcome_str,
                                old_cost=0,
                                new_cost=0,
                                best_cost=0
                            )

            # Extract repair operator statistics
            total_repair_counts = {}
            for repair_name, outcome_counts in alns_statistics.repair_operator_counts.items():
                total_repair_counts[repair_name] = sum(outcome_counts)

            for repair_name, outcome_counts in alns_statistics.repair_operator_counts.items():
                for outcome_idx, count in enumerate(outcome_counts):
                    outcome_values = list(Outcome)
                    if outcome_idx < len(outcome_values):
                        outcome_enum = outcome_values[outcome_idx]
                        outcome_str = outcome_map.get(outcome_enum, 'REJECTED')

                        for _ in range(count):
                            # 对repair算子进行记录，destroy_name设为'(All Destroys)'表示综合统计
                            operator_analyzer.record_iteration(
                                destroy_name='(All Destroys)',  # 表示这是repair算子的综合统计
                                repair_name=repair_name,
                                outcome=outcome_str,
                                old_cost=0,
                                new_cost=0,
                                best_cost=0
                            )

        return result

    def _print_summary(self, final_routes, routing_info):
        """Print optimization summary"""
        print("\n" + "=" * 70)
        print("TWO-STAGE ROUTING OPTIMIZATION SUMMARY")
        print("=" * 70)
        print(f"Stage 1: Path planning (no customer assignment)")
        print(f"  Cluster centers: {len(routing_info['stage1_centers'])}")
        print(f"\nStage 2: ALNS intra-cluster optimization")
        print(f"  Routes generated: {len(routing_info['stage2_routes'])}")
        print(f"  ALNS solutions: {len(routing_info['stage2_solutions'])}")
        print(f"  Noise routes: {len(routing_info['noise_routes'])}")
        print(f"\nTotal routes: {len(final_routes)}")
        print(f"Total customers: {sum(len(route) for route in final_routes)}")

        # Calculate and display costs
        if final_routes:
            final_state = CvrpState(final_routes, data=self.data)
            total_cost = final_state.objective()
            print(f"Total solution cost: {total_cost:.2f}")

        print(f"Total time: {routing_info['total_time']:.2f}s")
        print("=" * 70)