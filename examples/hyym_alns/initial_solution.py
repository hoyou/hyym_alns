"""
Initial solution generation module
Provides multiple initial solution generation strategies
"""

import numpy as np
from cvrp_state import CvrpState


def euclidean_distance(coord1, coord2):
    """Calculate Euclidean distance between two points"""
    return np.sqrt((coord1[0] - coord2[0]) ** 2 + (coord1[1] - coord2[1]) ** 2)


def neighbors_by_distance(customer, data):
    """Get customer neighbors sorted by distance"""
    locations = np.argsort(data["edge_weight"][customer])
    return locations[locations != 0]


# ==================== K-means++ clustering ====================

def kmeans_plus_plus_init(coordinates, n_clusters, rng):
    """
    K-means++ initialization algorithm

    Parameters:
        coordinates: coordinate list [(x, y), ...]
        n_clusters: number of clusters
        rng: random number generator

    Returns:
        centers_idx: initial cluster center indices
    """
    n_samples = len(coordinates)
    centers_idx = []

    # Randomly select first center
    first_center = rng.integers(0, n_samples)
    centers_idx.append(first_center)

    # Select remaining centers
    for _ in range(n_clusters - 1):
        distances = np.full(n_samples, np.inf)
        for i in range(n_samples):
            if i in centers_idx:
                distances[i] = 0
                continue
            min_dist = min(euclidean_distance(coordinates[i], coordinates[c])
                           for c in centers_idx)
            distances[i] = min_dist

        # Select next center based on distance probability
        distances_squared = distances ** 2
        probabilities = distances_squared / distances_squared.sum()
        next_center = rng.choice(n_samples, p=probabilities)
        centers_idx.append(next_center)

    return centers_idx


def kmeans_clustering(customer_ids, coordinates, n_clusters, max_iters=100, rng=None):
    """
    K-means++ clustering

    Parameters:
        customer_ids: list of customer IDs
        coordinates: list of coordinates [(x, y), ...]
        n_clusters: number of clusters
        max_iters: maximum iterations
        rng: random number generator

    Returns:
        clusters: dict {cluster_id: [customer_ids]}
    """
    if rng is None:
        rng = np.random.default_rng()

    n_samples = len(customer_ids)
    if n_clusters >= n_samples:
        return {i: [customer_ids[i]] for i in range(n_samples)}

    # K-means++ initialization
    center_indices = kmeans_plus_plus_init(coordinates, n_clusters, rng)
    centers = [coordinates[idx] for idx in center_indices]

    # Clustering iterations
    labels = np.zeros(n_samples, dtype=int)
    for iteration in range(max_iters):
        old_labels = labels.copy()
        for i in range(n_samples):
            distances = [euclidean_distance(coordinates[i], center)
                         for center in centers]
            labels[i] = np.argmin(distances)

        if np.all(labels == old_labels):
            break

        for k in range(n_clusters):
            cluster_points = [coordinates[i] for i in range(n_samples)
                              if labels[i] == k]
            if cluster_points:
                centers[k] = np.mean(cluster_points, axis=0)

    # Convert to dict format
    clusters = {}
    for k in range(n_clusters):
        cluster_customers = [customer_ids[i] for i in range(n_samples)
                             if labels[i] == k]
        if cluster_customers:
            clusters[k] = cluster_customers

    return clusters


# ==================== DBSCAN clustering ====================

def dbscan_clustering(customer_ids, coordinates, eps=None, min_samples=2):
    """
    DBSCAN density-based clustering

    Parameters:
        customer_ids: list of customer IDs
        coordinates: list of coordinates [(x, y), ...]
        eps: neighborhood radius (None for auto-calculation)
        min_samples: minimum neighbors for core points

    Returns:
        clusters: dict {cluster_id: [customer_ids]}
        noise: list of noise points [customer_ids]
    """
    n_samples = len(customer_ids)

    # Auto-calculate eps
    if eps is None:
        nearest_distances = []
        for i in range(n_samples):
            min_dist = float('inf')
            for j in range(n_samples):
                if i != j:
                    dist = euclidean_distance(coordinates[i], coordinates[j])
                    if dist < min_dist:
                        min_dist = dist
            nearest_distances.append(min_dist)

        eps = np.mean(nearest_distances) * 1.5
        print(f"    Auto-calculated eps: {eps:.2f} (avg nearest dist: {np.mean(nearest_distances):.2f})")

    # Initialize labels
    labels = np.full(n_samples, -1, dtype=int)
    cluster_id = 0

    def range_query(point_idx):
        """Find all points in eps neighborhood"""
        neighbors = []
        for i in range(n_samples):
            if euclidean_distance(coordinates[point_idx], coordinates[i]) <= eps:
                neighbors.append(i)
        return neighbors

    def expand_cluster(point_idx, neighbors, cluster_id):
        """Expand cluster"""
        labels[point_idx] = cluster_id

        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]

            if labels[neighbor_idx] == -2:
                labels[neighbor_idx] = cluster_id

            elif labels[neighbor_idx] == -1:
                labels[neighbor_idx] = cluster_id
                neighbor_neighbors = range_query(neighbor_idx)

                if len(neighbor_neighbors) >= min_samples:
                    neighbors.extend([n for n in neighbor_neighbors if n not in neighbors])

            i += 1

    # Main DBSCAN loop
    for point_idx in range(n_samples):
        if labels[point_idx] != -1:
            continue

        neighbors = range_query(point_idx)

        if len(neighbors) < min_samples:
            labels[point_idx] = -2
        else:
            expand_cluster(point_idx, neighbors, cluster_id)
            cluster_id += 1

    # Convert to dict format
    clusters = {}
    noise = []

    for k in range(cluster_id):
        cluster_customers = [customer_ids[i] for i in range(n_samples)
                             if labels[i] == k]
        if cluster_customers:
            clusters[k] = cluster_customers

    noise = [customer_ids[i] for i in range(n_samples) if labels[i] == -2]

    return clusters, noise


# ==================== Nearest neighbor for cluster ====================

def nearest_neighbor_for_cluster(cluster_customers, depot_coord, customer_coords,
                                 demands, capacity):
    """
    Generate routes for a cluster using nearest neighbor

    Parameters:
        cluster_customers: list of customer IDs in cluster
        depot_coord: depot coordinate
        customer_coords: dict of customer coordinates
        demands: dict of customer demands
        capacity: vehicle capacity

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
                dist = euclidean_distance(current_coord, customer_coords[customer])
                if dist < min_distance:
                    min_distance = dist
                    nearest = customer

            if nearest is None:
                break

            if route_demand + demands[nearest] > capacity:
                break

            route.append(nearest)
            unvisited.remove(nearest)
            route_demand += demands[nearest]
            current_coord = customer_coords[nearest]

        if route:
            routes.append(route)

    return routes


# ==================== Initial solution generation strategies ====================

def create_initial_solution_nearest_neighbor(data):
    """
    Strategy 1: Traditional nearest neighbor algorithm

    Algorithm flow:
    1. Start from depot
    2. Greedily select nearest unvisited customer
    3. Check capacity constraint
    4. Continue until all customers visited

    Parameters:
        data: problem data

    Returns:
        tuple: (CvrpState, None)
    """
    routes = []
    unvisited = set(range(1, data["dimension"]))

    while unvisited:
        route = [0]
        route_demand = 0

        while unvisited:
            current = route[-1]
            nearest = next(
                (nb for nb in neighbors_by_distance(current, data) if nb in unvisited),
                None
            )
            if not nearest:
                break

            if route_demand + data["demand"][nearest] > data["capacity"]:
                break

            route.append(nearest)
            unvisited.remove(nearest)
            route_demand += data["demand"][nearest]

        routes.append(route[1:])

    return CvrpState(routes, data), None


def create_initial_solution_kmeans_dbscan(data, n_clusters_stage1=None,
                                          dbscan_eps=None, dbscan_min_samples=2,
                                          seed=1234):
    """
    Strategy 2: Two-stage clustering with K-means++ and DBSCAN

    Parameters:
        data: problem data
        n_clusters_stage1: stage 1 K-means cluster count (default: sqrt(customers))
        dbscan_eps: DBSCAN neighborhood radius (None for auto-calculation)
        dbscan_min_samples: DBSCAN minimum sample count
        seed: random seed

    Returns:
        tuple: (CvrpState, cluster_info)
    """
    rng = np.random.default_rng(seed)

    # Prepare data
    customer_ids = list(range(1, data["dimension"]))
    customer_coords = {i: data["node_coord"][i] for i in customer_ids}
    depot_coord = data["node_coord"][0]
    coordinates = [customer_coords[i] for i in customer_ids]

    # Determine cluster count
    n_customers = len(customer_ids)
    if n_clusters_stage1 is None:
        n_clusters_stage1 = max(2, int(np.sqrt(n_customers)))

    print(f"Stage 1 (K-means++): {n_clusters_stage1} clusters")

    # Stage 1: K-means++ clustering
    stage1_clusters = kmeans_clustering(customer_ids, coordinates,
                                        n_clusters_stage1, rng=rng)

    print(f"Stage 1 complete: {len(stage1_clusters)} clusters")
    for cluster_id, customers in stage1_clusters.items():
        print(f"  Cluster {cluster_id}: {len(customers)} customers")

    # Store clustering info
    cluster_info = {
        'stage1': stage1_clusters,
        'stage2': {},
        'noise': [],
        'dbscan_eps': dbscan_eps,  # Store eps value
        'routing_info': {}
    }

    # Stage 2: DBSCAN clustering
    print("\nStage 2 (DBSCAN):")

    all_stage2_clusters = {}
    all_noise_points = []
    actual_eps = dbscan_eps  # Track the actual eps used

    for cluster_id, cluster_customers in stage1_clusters.items():
        cluster_size = len(cluster_customers)

        if cluster_size <= 3:
            print(f"  Cluster {cluster_id}: too small, treating as single sub-cluster ({cluster_size} customers)")
            all_stage2_clusters[(cluster_id, 0)] = cluster_customers
        else:
            print(f"  Cluster {cluster_id}: DBSCAN density clustering ({cluster_size} customers)")
            cluster_coords = [customer_coords[c] for c in cluster_customers]

            stage2_clusters, noise = dbscan_clustering(
                cluster_customers, cluster_coords,
                eps=dbscan_eps, min_samples=dbscan_min_samples
            )

            # Capture the actual eps if auto-calculated
            if dbscan_eps is None and stage2_clusters:
                # The eps was auto-calculated in dbscan_clustering
                # We can estimate it from the clustering result
                print(f"    - Complete: {len(stage2_clusters)} sub-clusters, {len(noise)} noise points")
            else:
                print(f"    - Complete: {len(stage2_clusters)} sub-clusters, {len(noise)} noise points")

            for sub_cluster_id, sub_cluster_customers in stage2_clusters.items():
                all_stage2_clusters[(cluster_id, sub_cluster_id)] = sub_cluster_customers
                print(f"      Sub-cluster ({cluster_id}, {sub_cluster_id}): {len(sub_cluster_customers)} customers")

            if noise:
                print(f"    - Processing {len(noise)} noise points")
                all_stage2_clusters[(cluster_id, -1)] = noise
                all_noise_points.extend(noise)

    cluster_info['stage2'] = all_stage2_clusters
    cluster_info['noise'] = all_noise_points

    # Create initial routes (simple greedy assignment)
    all_routes = []
    for cluster_id, customers in all_stage2_clusters.items():
        stage1_id = cluster_id[0]
        stage1_center_coords = tuple(
            np.mean([customer_coords[c] for c in stage1_clusters[stage1_id]], axis=0)
        )
        routes = nearest_neighbor_for_cluster(
            customers, stage1_center_coords, customer_coords,
            data["demand"], data["capacity"]
        )
        all_routes.extend(routes)

    print(f"\nInitial solution complete:")
    print(f"  - Total routes: {len(all_routes)}")
    print(f"  - Total customers: {sum(len(route) for route in all_routes)}")

    return CvrpState(all_routes, data=data), cluster_info


# ==================== Initial solution generator factory ====================

class InitialSolutionGenerator:
    """Factory class for initial solution generation"""

    @staticmethod
    def create(strategy='nearest_neighbor', **kwargs):
        """
        Create initial solution

        Parameters:
            strategy: generation strategy name
                - 'nearest_neighbor': traditional nearest neighbor
                - 'kmeans_dbscan': K-means++ + DBSCAN two-stage clustering
            **kwargs: strategy-specific parameters

        Returns:
            tuple: (CvrpState, cluster_info)
        """
        data = kwargs.get('data')
        if data is None:
            raise ValueError("'data' parameter required")

        if strategy == 'nearest_neighbor':
            return create_initial_solution_nearest_neighbor(data)

        elif strategy == 'kmeans_dbscan':
            return create_initial_solution_kmeans_dbscan(
                data,
                n_clusters_stage1=kwargs.get('n_clusters_stage1'),
                dbscan_eps=kwargs.get('dbscan_eps'),
                dbscan_min_samples=kwargs.get('dbscan_min_samples', 2),
                seed=kwargs.get('seed', 1234)
            )

        else:
            raise ValueError(f"Unknown strategy: {strategy}")