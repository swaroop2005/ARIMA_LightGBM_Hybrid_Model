import numpy as np
import pandas as pd
import random
from optimization_config import OptimizationConfig, kmeans_initialization, allocate_flows_with_conservation


# ============================================================================
# STRICT CONSTRAINT REPAIR
# ============================================================================

def repair_solution_strict(solution, biomass_df, distance_matrix, config):
    """
    Strictly enforce 80% utilization constraint
    Add depots iteratively until constraint is met
    """

    total_forecast = biomass_df['forecasted_biomass'].sum()
    target_collection = config.MIN_UTILIZATION * total_forecast

    max_attempts = 10
    attempt = 0

    while attempt < max_attempts:
        total_collected = sum(solution['flows']['site_to_depot'].values())

        if total_collected >= target_collection - 1e-3:
            return solution

        shortfall = target_collection - total_collected
        print(f"  Repair attempt {attempt+1}: {total_collected/total_forecast:.2%} → need {config.MIN_UTILIZATION:.0%}")

        depots = solution['depots'].copy()

        if len(depots) >= config.MAX_DEPOTS:
            print(f"  Warning: Already at max depots ({config.MAX_DEPOTS}), cannot add more")
            break

        # Find sites with highest uncollected biomass
        collected_per_site = {}
        for (site, depot), flow in solution['flows']['site_to_depot'].items():
            collected_per_site[site] = collected_per_site.get(site, 0) + flow

        uncollected = []
        for i in range(len(biomass_df)):
            forecast = biomass_df.iloc[i]['forecasted_biomass']
            collected = collected_per_site.get(i, 0)
            gap = forecast - collected
            if gap > 0.1:
                uncollected.append((i, gap))

        if not uncollected:
            break

        uncollected.sort(key=lambda x: x[1], reverse=True)

        # Add depots at top uncollected sites
        n_to_add = min(config.MAX_DEPOTS - len(depots), 5, len(uncollected))

        for i in range(n_to_add):
            new_depot = uncollected[i][0]
            if new_depot not in depots:
                depots.append(new_depot)

        # Reallocate with new depots
        flows = allocate_flows_with_conservation(depots, solution['refineries'],
                                                  biomass_df, distance_matrix, config)

        solution['depots'] = depots
        solution['flows'] = flows

        attempt += 1

    # Final check
    total_collected = sum(solution['flows']['site_to_depot'].values())
    utilization = total_collected / total_forecast

    if utilization < config.MIN_UTILIZATION - 1e-6:
        print(f"  WARNING: Could not reach {config.MIN_UTILIZATION:.0%}, achieved {utilization:.2%}")

    return solution


# ============================================================================
# COST CALCULATION WITH REFINERY DIVERSITY PENALTY
# ============================================================================

def calculate_cost(solution, biomass_df, distance_matrix, config):
    """Calculate cost with penalty for too few refineries"""

    flows = solution.get('flows', {})

    # Transport cost
    transport_cost = 0
    if 'site_to_depot' in flows:
        for (site, depot), flow in flows['site_to_depot'].items():
            transport_cost += distance_matrix[site, depot] * flow

    if 'depot_to_refinery' in flows:
        for (depot, refinery), flow in flows['depot_to_refinery'].items():
            transport_cost += distance_matrix[depot, refinery] * flow

    # Underutilization cost
    underutil_cost = 0

    depot_usage = {}
    if 'site_to_depot' in flows:
        for (site, depot), flow in flows['site_to_depot'].items():
            depot_usage[depot] = depot_usage.get(depot, 0) + flow

    for depot in solution['depots']:
        unused = config.DEPOT_CAPACITY - depot_usage.get(depot, 0)
        underutil_cost += max(0, unused)

    refinery_usage = {}
    if 'depot_to_refinery' in flows:
        for (depot, refinery), flow in flows['depot_to_refinery'].items():
            refinery_usage[refinery] = refinery_usage.get(refinery, 0) + flow

    for refinery in solution['refineries']:
        unused = config.REFINERY_CAPACITY - refinery_usage.get(refinery, 0)
        underutil_cost += max(0, unused)

    # Refinery diversity penalty - encourage using multiple refineries
    active_refineries = sum(1 for r in solution['refineries'] if refinery_usage.get(r, 0) > 100)

    diversity_penalty = 0
    if active_refineries < 2:
        diversity_penalty = config.REFINERY_DIVERSITY_BONUS * (3 - active_refineries)

    total_cost = (config.ALPHA * transport_cost +
                  config.GAMMA * underutil_cost +
                  diversity_penalty)

    return total_cost


# ============================================================================
# SIMULATED ANNEALING (UPDATED WITH NEW COST)
# ============================================================================

def generate_neighbor(solution, biomass_df, distance_matrix, config, T, T_initial):
    """Generate neighbor solution"""

    n_sites = len(biomass_df)
    neighbor = {
        'depots': solution['depots'].copy(),
        'refineries': solution['refineries'].copy()
    }

    is_early = T > 0.5 * T_initial
    strategy = random.choice(['replace_depot', 'add_depot', 'remove_depot', 'swap_refinery', 'add_refinery'])

    if strategy == 'replace_depot' and len(neighbor['depots']) > 0:
        old_depot = random.choice(neighbor['depots'])
        neighbor['depots'].remove(old_depot)

        distances = distance_matrix[old_depot, :]
        candidates = np.argsort(distances)[1:101] if is_early else np.argsort(distances)[1:26]
        new_depot = random.choice(candidates)

        if new_depot not in neighbor['depots']:
            neighbor['depots'].append(int(new_depot))

    elif strategy == 'add_depot' and len(neighbor['depots']) < config.MAX_DEPOTS:
        new_depot = random.randint(0, n_sites - 1)
        if new_depot not in neighbor['depots']:
            neighbor['depots'].append(new_depot)

    elif strategy == 'remove_depot' and len(neighbor['depots']) > 10:
        neighbor['depots'].remove(random.choice(neighbor['depots']))

    elif strategy == 'swap_refinery' and len(neighbor['refineries']) > 2:
        old_refinery = random.choice(neighbor['refineries'])
        neighbor['refineries'].remove(old_refinery)

        if len(neighbor['depots']) > 0:
            new_refinery = random.choice(neighbor['depots'])
            if new_refinery not in neighbor['refineries']:
                neighbor['refineries'].append(new_refinery)

    elif strategy == 'add_refinery' and len(neighbor['refineries']) < config.MAX_REFINERIES:
        if len(neighbor['depots']) > 0:
            new_refinery = random.choice(neighbor['depots'])
            if new_refinery not in neighbor['refineries']:
                neighbor['refineries'].append(new_refinery)

    flows = allocate_flows_with_conservation(neighbor['depots'], neighbor['refineries'],
                                              biomass_df, distance_matrix, config)
    neighbor['flows'] = flows

    return neighbor


def simulated_annealing(initial_solution, biomass_df, distance_matrix, config):
    """Simulated Annealing with updated cost function"""

    print(f"\n{'='*70}")
    print("SIMULATED ANNEALING")
    print(f"{'='*70}")

    flows = allocate_flows_with_conservation(initial_solution['depots'],
                                              initial_solution['refineries'],
                                              biomass_df, distance_matrix, config)

    current_solution = {
        'depots': initial_solution['depots'].copy(),
        'refineries': initial_solution['refineries'].copy(),
        'flows': flows
    }

    current_solution = repair_solution_strict(current_solution, biomass_df, distance_matrix, config)
    current_cost = calculate_cost(current_solution, biomass_df, distance_matrix, config)

    best_solution = {
        'depots': current_solution['depots'].copy(),
        'refineries': current_solution['refineries'].copy(),
        'flows': current_solution['flows'].copy()
    }
    best_cost = current_cost

    T = config.SA_T_INITIAL
    iteration = 0
    improvements = 0

    while T > config.SA_T_MIN and iteration < config.SA_MAX_ITERATIONS:
        neighbor = generate_neighbor(current_solution, biomass_df, distance_matrix,
                                     config, T, config.SA_T_INITIAL)

        if neighbor is None:
            T *= config.SA_ALPHA
            iteration += 1
            continue

        neighbor = repair_solution_strict(neighbor, biomass_df, distance_matrix, config)
        neighbor_cost = calculate_cost(neighbor, biomass_df, distance_matrix, config)

        delta_cost = neighbor_cost - current_cost

        if delta_cost < 0:
            current_solution = neighbor
            current_cost = neighbor_cost
            improvements += 1

            if current_cost < best_cost:
                best_solution = {
                    'depots': current_solution['depots'].copy(),
                    'refineries': current_solution['refineries'].copy(),
                    'flows': current_solution['flows'].copy()
                }
                best_cost = current_cost
        else:
            probability = np.exp(-delta_cost / T)
            if random.random() < probability:
                current_solution = neighbor
                current_cost = neighbor_cost

        T *= config.SA_ALPHA
        iteration += 1

        if iteration % 500 == 0:
            active_ref = sum(1 for r in current_solution['refineries']
                           if sum(v for (d,ref),v in current_solution['flows']['depot_to_refinery'].items() if ref==r) > 100)
            print(f"  Iter {iteration:4d}: T={T:6.1f} | Best={best_cost:12,.2f} | Active Ref: {active_ref}")

    print(f"\nSA Complete: {improvements} improvements")

    return best_solution


# ============================================================================
# COMPLETE OPTIMIZATION PIPELINE
# ============================================================================

def optimize_for_year(biomass_df, distance_matrix, year, config,
                      initial_depots=None, initial_refineries=None):
    """
    Optimize supply chain for a specific year

    Args:
        biomass_df: DataFrame with forecasted biomass
        distance_matrix: Distance matrix
        year: Year to optimize for (2018 or 2019)
        config: OptimizationConfig instance
        initial_depots: Optional pre-determined depot locations
        initial_refineries: Optional pre-determined refinery locations

    Returns:
        solution: Optimized solution dict
    """

    print(f"\n{'='*70}")
    print(f"OPTIMIZING FOR YEAR {year}")
    print(f"{'='*70}")

    # Prepare biomass data
    biomass_opt = biomass_df.copy()
    biomass_opt['forecasted_biomass'] = biomass_opt[str(year)]

    print(f"Total forecasted: {biomass_opt['forecasted_biomass'].sum():,.2f}")

    # Use provided facilities or initialize with K-Means
    if initial_depots is not None and initial_refineries is not None:
        print(f"Using provided facilities: {len(initial_depots)} depots, {len(initial_refineries)} refineries")
        depots = initial_depots
        refineries = initial_refineries
    else:
        depots, refineries = kmeans_initialization(
            biomass_opt,
            n_depots=config.KMEANS_DEPOTS_INIT,
            n_refineries=config.KMEANS_REFINERIES_INIT
        )

    initial_solution = {'depots': depots, 'refineries': refineries}

    # Allocate flows
    flows = allocate_flows_with_conservation(depots, refineries, biomass_opt,
                                              distance_matrix, config)
    initial_solution['flows'] = flows

    # Repair to meet constraints
    initial_solution = repair_solution_strict(initial_solution, biomass_opt,
                                               distance_matrix, config)

    # Optimize with SA
    final_solution = simulated_annealing(initial_solution, biomass_opt,
                                          distance_matrix, config)

    # Final stats
    total_collected = sum(final_solution['flows']['site_to_depot'].values())
    total_forecast = biomass_opt['forecasted_biomass'].sum()
    utilization = total_collected / total_forecast

    print(f"\nFinal Solution for {year}:")
    print(f"  Depots: {len(final_solution['depots'])}")
    print(f"  Refineries: {len(final_solution['refineries'])}")
    print(f"  Utilization: {utilization:.2%}")

    return final_solution
