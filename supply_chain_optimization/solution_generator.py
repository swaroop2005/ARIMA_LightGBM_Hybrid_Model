import numpy as np
import pandas as pd


# ============================================================================
# COMPLETE SOLUTION CSV GENERATION (CORRECTED FORMAT)
# ============================================================================

def generate_complete_solution_csv(solution_2018, solution_2019,
                                    biomass_df, output_file='solution.csv'):
    """
    Generate solution.csv in EXACT Shell.ai required format

    Required data_types:
    1. depot_location (same for 2018 and 2019)
    2. refinery_location (same for 2018 and 2019)
    3. biomass_forecast (for 2018 and 2019)
    4. biomass_demand_supply (i→j flows for 2018 and 2019)
    5. pellet_demand_supply (j→k flows for 2018 and 2019)

    Format: [year, data_type, source_index, destination_index, value]

    Rules:
    - depot_location: destination_index = NaN, value = NaN
    - refinery_location: destination_index = NaN, value = NaN
    - biomass_forecast: destination_index = NaN, value = forecasted amount
    - All indices: 0 to 2417
    """

    print(f"\n{'='*70}")
    print("GENERATING COMPLETE SOLUTION CSV")
    print(f"{'='*70}")

    rows = []

    # Use depots and refineries from 2018 (same for both years)
    depots = solution_2018['depots']
    refineries = solution_2018['refineries']

    print(f"\nFacilities (same for both years):")
    print(f"  Depots: {len(depots)}")
    print(f"  Refineries: {len(refineries)}")

    # ========================================
    # 1. DEPOT LOCATIONS (same for 2018 and 2019)
    # ========================================

    for depot in depots:
        # Year 2018
        rows.append({
            'year': 2018,
            'data_type': 'depot_location',
            'source_index': depot,
            'destination_index': '',
            'value': ''
        })
        # Year 2019
        rows.append({
            'year': 2019,
            'data_type': 'depot_location',
            'source_index': depot,
            'destination_index': '',
            'value': ''
        })

    # ========================================
    # 2. REFINERY LOCATIONS (same for 2018 and 2019)
    # ========================================

    for refinery in refineries:
        # Year 2018
        rows.append({
            'year': 2018,
            'data_type': 'refinery_location',
            'source_index': refinery,
            'destination_index': '',
            'value': ''
        })
        # Year 2019
        rows.append({
            'year': 2019,
            'data_type': 'refinery_location',
            'source_index': refinery,
            'destination_index': '',
            'value': ''
        })

    # ========================================
    # 3. BIOMASS FORECAST (for all 2418 sites, both years)
    # ========================================

    n_sites = len(biomass_df)

    # Year 2018
    for site_idx in range(n_sites):
        forecast_value = biomass_df.iloc[site_idx]['2018']
        rows.append({
            'year': 2018,
            'data_type': 'biomass_forecast',
            'source_index': site_idx,
            'destination_index': '',
            'value': forecast_value
        })

    # Year 2019
    for site_idx in range(n_sites):
        forecast_value = biomass_df.iloc[site_idx]['2019']
        rows.append({
            'year': 2019,
            'data_type': 'biomass_forecast',
            'source_index': site_idx,
            'destination_index': '',
            'value': forecast_value
        })

    # ========================================
    # 4. BIOMASS DEMAND SUPPLY (site → depot flows)
    # ========================================

    # Year 2018
    for (site, depot), flow in solution_2018['flows']['site_to_depot'].items():
        if flow > 1e-6:
            rows.append({
                'year': 2018,
                'data_type': 'biomass_demand_supply',
                'source_index': site,
                'destination_index': depot,
                'value': flow
            })

    # Year 2019
    for (site, depot), flow in solution_2019['flows']['site_to_depot'].items():
        if flow > 1e-6:
            rows.append({
                'year': 2019,
                'data_type': 'biomass_demand_supply',
                'source_index': site,
                'destination_index': depot,
                'value': flow
            })

    # ========================================
    # 5. PELLET DEMAND SUPPLY (depot → refinery flows)
    # ========================================

    # Year 2018
    for (depot, refinery), flow in solution_2018['flows']['depot_to_refinery'].items():
        if flow > 1e-6:
            rows.append({
                'year': 2018,
                'data_type': 'pellet_demand_supply',
                'source_index': depot,
                'destination_index': refinery,
                'value': flow
            })

    # Year 2019
    for (depot, refinery), flow in solution_2019['flows']['depot_to_refinery'].items():
        if flow > 1e-6:
            rows.append({
                'year': 2019,
                'data_type': 'pellet_demand_supply',
                'source_index': depot,
                'destination_index': refinery,
                'value': flow
            })

    # ========================================
    # CREATE DATAFRAME AND SAVE
    # ========================================

    df = pd.DataFrame(rows)

    # Ensure correct column order
    df = df[['year', 'data_type', 'source_index', 'destination_index', 'value']]

    # Save to CSV
    df.to_csv(output_file, index=False)

    # Print summary
    print(f"\nGenerated records:")
    print(f"  Depot locations (2018+2019): {len([r for r in rows if r['data_type']=='depot_location'])}")
    print(f"  Refinery locations (2018+2019): {len([r for r in rows if r['data_type']=='refinery_location'])}")
    print(f"  Biomass forecast (2018+2019): {len([r for r in rows if r['data_type']=='biomass_forecast'])}")
    print(f"  Biomass flows (2018+2019): {len([r for r in rows if r['data_type']=='biomass_demand_supply'])}")
    print(f"  Pellet flows (2018+2019): {len([r for r in rows if r['data_type']=='pellet_demand_supply'])}")
    print(f"\nTotal records: {len(rows)}")
    print(f"Saved to: {output_file}")

    # Verification
    print(f"\n{'='*70}")
    print("VERIFICATION")
    print(f"{'='*70}")

    # Check 2018 utilization
    total_forecast_2018 = biomass_df['2018'].sum()
    total_collected_2018 = sum(solution_2018['flows']['site_to_depot'].values())
    util_2018 = total_collected_2018 / total_forecast_2018

    print(f"\n2018:")
    print(f"  Total forecasted: {total_forecast_2018:,.2f}")
    print(f"  Total collected: {total_collected_2018:,.2f}")
    print(f"  Utilization: {util_2018:.2%} {'✓' if util_2018 >= 0.80 else '✗'}")

    # Check 2019 utilization
    total_forecast_2019 = biomass_df['2019'].sum()
    total_collected_2019 = sum(solution_2019['flows']['site_to_depot'].values())
    util_2019 = total_collected_2019 / total_forecast_2019

    print(f"\n2019:")
    print(f"  Total forecasted: {total_forecast_2019:,.2f}")
    print(f"  Total collected: {total_collected_2019:,.2f}")
    print(f"  Utilization: {util_2019:.2%} {'✓' if util_2019 >= 0.80 else '✗'}")

    # Check flow conservation
    print(f"\nFlow Conservation Check:")

    def check_flow_conservation(solution, year):
        depot_in = {}
        depot_out = {}

        for (site, depot), flow in solution['flows']['site_to_depot'].items():
            depot_in[depot] = depot_in.get(depot, 0) + flow

        for (depot, refinery), flow in solution['flows']['depot_to_refinery'].items():
            depot_out[depot] = depot_out.get(depot, 0) + flow

        violations = []
        for depot in solution['depots']:
            in_flow = depot_in.get(depot, 0)
            out_flow = depot_out.get(depot, 0)
            diff = abs(in_flow - out_flow)

            if diff > 1e-3:
                violations.append((depot, in_flow, out_flow, diff))

        return violations

    violations_2018 = check_flow_conservation(solution_2018, 2018)
    violations_2019 = check_flow_conservation(solution_2019, 2019)

    if not violations_2018:
        print(f"  2018: ✓ All depots conserve flow")
    else:
        print(f"  2018: ✗ {len(violations_2018)} violations")
        for depot, in_f, out_f, diff in violations_2018[:5]:
            print(f"    Depot {depot}: in={in_f:.2f}, out={out_f:.2f}, diff={diff:.2f}")

    if not violations_2019:
        print(f"  2019: ✓ All depots conserve flow")
    else:
        print(f"  2019: ✗ {len(violations_2019)} violations")
        for depot, in_f, out_f, diff in violations_2019[:5]:
            print(f"    Depot {depot}: in={in_f:.2f}, out={out_f:.2f}, diff={diff:.2f}")

    # Check active refineries
    active_ref_2018 = sum(1 for r in refineries
                         if sum(v for (d,ref),v in solution_2018['flows']['depot_to_refinery'].items() if ref==r) > 100)
    active_ref_2019 = sum(1 for r in refineries
                         if sum(v for (d,ref),v in solution_2019['flows']['depot_to_refinery'].items() if ref==r) > 100)

    print(f"\nActive Refineries:")
    print(f"  2018: {active_ref_2018}/{len(refineries)} {'✓' if active_ref_2018 >= 2 else '☢'}")
    print(f"  2019: {active_ref_2019}/{len(refineries)} {'✓' if active_ref_2019 >= 2 else '☢'}")

    return df


def generate_multi_year_solution_csv(all_solutions, biomass_df, output_file="solution_all_years.csv"):

    print("\n" + "="*70)
    print("GENERATING MULTI-YEAR SOLUTION CSV")
    print("="*70)

    rows = []

    # Use infrastructure from base year
    sample_year = list(all_solutions.keys())[0]
    depots = all_solutions[sample_year]['solution']['depots']
    refineries = all_solutions[sample_year]['solution']['refineries']

    # depot locations
    for d in depots:
        rows.append({
            'year': 'all',
            'data_type': 'depot_location',
            'source_index': d,
            'destination_index': '',
            'value': ''
        })

    # refinery locations
    for r in refineries:
        rows.append({
            'year': 'all',
            'data_type': 'refinery_location',
            'source_index': r,
            'destination_index': '',
            'value': ''
        })

    # loop all years
    for year, data in all_solutions.items():
        solution = data['solution']

        # forecast
        for i in range(len(biomass_df)):
            rows.append({
                'year': year,
                'data_type': 'biomass_forecast',
                'source_index': i,
                'destination_index': '',
                'value': biomass_df.iloc[i][str(year)]
            })

        # site → depot
        for (i, j), flow in solution['flows']['site_to_depot'].items():
            if flow > 1e-6:
                rows.append({
                    'year': year,
                    'data_type': 'biomass_demand_supply',
                    'source_index': i,
                    'destination_index': j,
                    'value': flow
                })

        # depot → refinery
        for (j, k), flow in solution['flows']['depot_to_refinery'].items():
            if flow > 1e-6:
                rows.append({
                    'year': year,
                    'data_type': 'pellet_demand_supply',
                    'source_index': j,
                    'destination_index': k,
                    'value': flow
                })

    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)

    print(f"\nSaved: {output_file}")
    return df


def extract_route_coordinates(all_solutions, biomass_df):
    """
    Convert index-based flows into coordinate-based routes
    """

    routes = []

    for year, data in all_solutions.items():
        solution = data['solution']

        # ---------------------------
        # Site → Depot routes
        # ---------------------------
        for (site, depot), flow in solution['flows']['site_to_depot'].items():

            if flow > 1e-6:
                routes.append({
                    'year': year,
                    'type': 'site_to_depot',
                    'source_lat': biomass_df.iloc[site]['Latitude'],
                    'source_lon': biomass_df.iloc[site]['Longitude'],
                    'dest_lat': biomass_df.iloc[depot]['Latitude'],
                    'dest_lon': biomass_df.iloc[depot]['Longitude'],
                    'flow': flow
                })

        # ---------------------------
        # Depot → Refinery routes
        # ---------------------------
        for (depot, refinery), flow in solution['flows']['depot_to_refinery'].items():

            if flow > 1e-6:
                routes.append({
                    'year': year,
                    'type': 'depot_to_refinery',
                    'source_lat': biomass_df.iloc[depot]['Latitude'],
                    'source_lon': biomass_df.iloc[depot]['Longitude'],
                    'dest_lat': biomass_df.iloc[refinery]['Latitude'],
                    'dest_lon': biomass_df.iloc[refinery]['Longitude'],
                    'flow': flow
                })

    routes_df = pd.DataFrame(routes)

    routes_df.to_csv("route_coordinates.csv", index=False)

    print("✅ Saved route_coordinates.csv")

    return routes_df
