from shared_algorithm import DecisionAlgorithm
from water_optimizer import optimize_water_allocation

def main():
    algo = DecisionAlgorithm()
    test_res = algo.run_shared_test_cases()
    print("=== Shared Test Cases Results ===")
    for k, v in test_res.items():
        dec = v["actual_output"].get("decision", v["actual_output"].get("error"))
        print(f"{k} [{v['name']}]: Passed={v['passed']} | Decision/Status: {dec}")

    sample_plots = [
        {'plot_id': 'Plot-1 (Tomatoes)', 'crop_type': 'Tomato', 'area_ha': 1.0, 'unconstrained_demand_liters': 10000, 'soil_moisture_pct': 16.0, 'threshold_pct': 27.0, 'priority': 1},
        {'plot_id': 'Plot-2 (Wheat)', 'crop_type': 'Wheat', 'area_ha': 2.0, 'unconstrained_demand_liters': 16000, 'soil_moisture_pct': 22.0, 'threshold_pct': 24.0, 'priority': 3},
        {'plot_id': 'Plot-3 (Cotton)', 'crop_type': 'Cotton', 'area_ha': 1.5, 'unconstrained_demand_liters': 12000, 'soil_moisture_pct': 20.0, 'threshold_pct': 25.0, 'priority': 2}
    ]
    opt = optimize_water_allocation(sample_plots, 20000)
    print("\n=== OR-Tools Optimization ===")
    print(f"Success: {opt['success']}")
    print(f"Budget: {opt['total_water_budget_liters']:,} L | Demand: {opt['total_unconstrained_demand_liters']:,} L | Allocated: {opt['total_allocated_liters']:,} L")
    for p in opt['plot_allocations']:
        print(f" -> {p['plot_id']}: Demand {p['unconstrained_demand_liters']:,} L -> Allocated {p['allocated_water_liters']:,} L ({p['demand_satisfaction_pct']}%)")

if __name__ == '__main__':
    main()
