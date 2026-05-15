import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import random
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# OPTIMIZATION CONFIGURATION
# ============================================================================

class OptimizationConfig:
    """Configuration for supply chain optimization"""

    DEPOT_CAPACITY = 20000
    REFINERY_CAPACITY = 100000
    MAX_DEPOTS = 25
    MAX_REFINERIES = 5
    MIN_UTILIZATION = 0.80

    # Adjusted cost weights to encourage multiple refineries
    ALPHA = 0.001
    BETA = 1.0
    GAMMA = 1.0
    REFINERY_DIVERSITY_BONUS = 500000  # Penalty for using too few refineries

    KMEANS_DEPOTS_INIT = 20
    KMEANS_REFINERIES_INIT = 4
    SA_T_INITIAL = 1000
    SA_T_MIN = 1
    SA_ALPHA = 0.95
    SA_MAX_ITERATIONS = 5000


# ============================================================================
# K-MEANS INITIALIZATION
# ============================================================================

def kmeans_initialization(biomass_df, n_depots, n_refineries, random_state=42):
    """K-Means initialization with guaranteed refinery diversity"""

    print(f"\nK-Means Initialization...")

    features = np.column_stack([
        biomass_df['Latitude'].values,
        biomass_df['Longitude'].values,
        biomass_df['forecasted_biomass'].values
    ])

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # Depot clustering
    kmeans_depots = KMeans(n_clusters=n_depots, init='k-means++',
                           n_init=10, random_state=random_state)
    kmeans_depots.fit(features_scaled)

    depot_locations = []
    for center in kmeans_depots.cluster_centers_:
        center_original = scaler.inverse_transform([center])[0]
        distances = np.sqrt(
            (biomass_df['Latitude'] - center_original[0])**2 +
            (biomass_df['Longitude'] - center_original[1])**2
        )
        depot_locations.append(int(distances.idxmin()))

    depot_locations = list(set(depot_locations))

    # Refinery clustering - ensure spatial diversity
    depot_features = features_scaled[depot_locations]

    # Use higher number to ensure we get enough refineries
    kmeans_refineries = KMeans(n_clusters=n_refineries,
                               init='k-means++', n_init=20,
                               random_state=random_state+100)
    kmeans_refineries.fit(depot_features)

    refinery_locations = []
    for center in kmeans_refineries.cluster_centers_:
        distances = np.linalg.norm(depot_features - center, axis=1)
        refinery_site = depot_locations[np.argmin(distances)]
        refinery_locations.append(int(refinery_site))

    # Ensure we have at least 3 refineries
    refinery_locations = list(set(refinery_locations))
    while len(refinery_locations) < min(3, n_refineries, len(depot_locations)):
        candidate = random.choice(depot_locations)
        if candidate not in refinery_locations:
            refinery_locations.append(candidate)

    print(f"  Initialized {len(depot_locations)} depots, {len(refinery_locations)} refineries")

    return depot_locations, refinery_locations


# ============================================================================
# FLOW ALLOCATION WITH STRICT FLOW CONSERVATION
# ============================================================================

def allocate_flows_with_conservation(depots, refineries, biomass_df, distance_matrix, config):
    """
    Allocate flows with STRICT flow conservation at depots
    Ensures: total inflow = total outflow for each depot
    """

    n_sites = len(biomass_df)
    flows = {'site_to_depot': {}, 'depot_to_refinery': {}}

    depot_remaining = {d: config.DEPOT_CAPACITY for d in depots}
    refinery_remaining = {r: config.REFINERY_CAPACITY for r in refineries}

    # Phase 1: Site → Depot (greedy by distance, prioritize high biomass)
    site_biomass = [(i, biomass_df.iloc[i]['forecasted_biomass'])
                    for i in range(n_sites)]
    site_biomass.sort(key=lambda x: x[1], reverse=True)

    for site_idx, biomass_available in site_biomass:
        if biomass_available <= 1e-6:
            continue

        best_depot = None
        best_distance = float('inf')

        for depot in depots:
            if depot_remaining[depot] > 1e-6:
                dist = distance_matrix[site_idx, depot]
                if dist < best_distance:
                    best_distance = dist
                    best_depot = depot

        if best_depot is not None:
            amount = min(biomass_available, depot_remaining[best_depot])
            if amount > 1e-6:
                flows['site_to_depot'][(site_idx, best_depot)] = amount
                depot_remaining[best_depot] -= amount

    # Phase 2: Calculate exact depot outputs
    depot_outputs = {d: 0.0 for d in depots}
    for (site, depot), flow in flows['site_to_depot'].items():
        depot_outputs[depot] += flow

    # Phase 3: Depot → Refinery with flow conservation
    # Distribute each depot's output across refineries to balance load

    for depot in depots:
        pellets_to_distribute = depot_outputs[depot]

        if pellets_to_distribute <= 1e-6:
            continue

        # Find refineries with capacity, sorted by distance
        available_refineries = []
        for refinery in refineries:
            if refinery_remaining[refinery] > 1e-6:
                dist = distance_matrix[depot, refinery]
                capacity = refinery_remaining[refinery]
                available_refineries.append((refinery, dist, capacity))

        available_refineries.sort(key=lambda x: x[1])  # Sort by distance

        # Distribute pellets across multiple refineries to use all capacity
        remaining = pellets_to_distribute

        for refinery, dist, capacity in available_refineries:
            if remaining <= 1e-6:
                break

            # Allocate to this refinery
            amount = min(remaining, capacity)

            if amount > 1e-6:
                flows['depot_to_refinery'][(depot, refinery)] = amount
                refinery_remaining[refinery] -= amount
                remaining -= amount

        # Handle any remaining (should be minimal due to large refinery capacity)
        if remaining > 1e-3:
            # Force allocation to nearest refinery even if over capacity slightly
            if available_refineries:
                nearest_refinery = available_refineries[0][0]
                key = (depot, nearest_refinery)
                flows['depot_to_refinery'][key] = flows['depot_to_refinery'].get(key, 0) + remaining

    return flows
