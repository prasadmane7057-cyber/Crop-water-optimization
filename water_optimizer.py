"""
CROP WATER ALLOCATION OPTIMIZER USING GOOGLE OR-TOOLS
Conforms to:
- Crop_Water_Optimization_Implementation_Guide.docx (Phase 6, Step 15)
- Crop_Water_Optimization_Project_Document.docx (Section 5, 11)

This module solves the multi-plot constrained water resource allocation problem.
When a farm has a limited total water budget (e.g. well, canal, or tank capacity),
OR-Tools solves a linear optimization program to allocate water across multiple crops/plots
to minimize drought stress and maximize total expected yield.
"""

try:
    from ortools.linear_solver import pywraplp
except ImportError:
    pywraplp = None
from typing import List, Dict, Any

# Crop Yield Response Factor to Water Stress (FAO Ky factor)
# Higher Ky means crop is more sensitive to water deficit
KY_WATER_STRESS_SENSITIVITY = {
    "Tomato": 1.05,
    "Maize": 1.25,
    "Sugarcane": 1.20,
    "Wheat": 1.00,
    "Cotton": 0.85,
    "Soybean": 0.85,
    "Chickpea": 0.70,
    "Onion": 1.10,
    "Rice": 1.15
}


def optimize_water_allocation(
    plots: List[Dict[str, Any]],
    total_water_budget_liters: float
) -> Dict[str, Any]:
    """
    Solves optimal water allocation among N plots under a total water supply constraint.
    
    Each plot dict contains:
    - plot_id: str (e.g. "Plot-A")
    - crop_type: str (e.g. "Tomato")
    - area_ha: float (e.g. 1.5)
    - unconstrained_demand_liters: float (e.g. 15,000)
    - soil_moisture_pct: float (e.g. 18.0)
    - threshold_pct: float (e.g. 26.0)
    - priority: int (1=highest, 5=lowest)
    
    Optimization Model:
    Variables:
      x_i = Water allocated to plot i (in Liters)
    Constraints:
      0 <= x_i <= unconstrained_demand_liters_i
      sum(x_i) <= total_water_budget_liters
    Objective:
      Maximize sum( x_i * weight_i )
      where weight_i combines priority, crop sensitivity Ky, and moisture deficit urgency.
    """
    # Create the linear solver with GLOP or SCIP
    solver = pywraplp.Solver.CreateSolver('GLOP') if pywraplp else None
    if solver is None and pywraplp:
        # Fallback to SCIP if GLOP is unavailable
        solver = pywraplp.Solver.CreateSolver('SCIP')
        
    if not solver and pywraplp:
        return {
            "success": False,
            "error": "OR-Tools linear solver could not be initialized."
        }
        
    n_plots = len(plots)
    alloc_vars = []
    
    total_unconstrained_demand = sum(p.get('unconstrained_demand_liters', 0.0) for p in plots)
    
    weights = []
    for i, plot in enumerate(plots):
        crop = plot.get('crop_type', 'Wheat')
        ky = KY_WATER_STRESS_SENSITIVITY.get(crop, 1.0)
        priority = int(plot.get('priority', 3))
        p_weight = max(1, 6 - priority)
        
        sm = float(plot.get('soil_moisture_pct', 25.0))
        th = float(plot.get('threshold_pct', 25.0))
        deficit_ratio = max(0.0, (th - sm) / th) if th > 0 else 0.0
        
        weight = p_weight * ky * (1.0 + deficit_ratio)
        weights.append(weight)

    if solver:
        for i, plot in enumerate(plots):
            max_demand = float(plot.get('unconstrained_demand_liters', 0.0))
            alloc_vars.append(solver.NumVar(0.0, max_demand, f"alloc_plot_{i}"))
        budget_constraint = solver.Constraint(0.0, float(total_water_budget_liters), "total_budget_limit")
        for var in alloc_vars:
            budget_constraint.SetCoefficient(var, 1.0)
        objective = solver.Objective()
        for i, weight in enumerate(weights):
            objective.SetCoefficient(alloc_vars[i], weight)
        objective.SetMaximization()
        status = solver.Solve()
        if status != pywraplp.Solver.OPTIMAL and status != pywraplp.Solver.FEASIBLE:
            return {"success": False, "error": "Optimizer failed to find a feasible allocation."}
        allocation_values = [var.solution_value() for var in alloc_vars]
        solver_name = "Google OR-Tools (Linear Programming GLOP/SCIP)"
    else:
        # The objective is linear, so allocating in descending weight order is
        # an exact solution when OR-Tools is unavailable.
        remaining = max(0.0, float(total_water_budget_liters))
        allocation_values = [0.0] * n_plots
        for i in sorted(range(n_plots), key=lambda j: weights[j], reverse=True):
            amount = min(float(plots[i].get('unconstrained_demand_liters', 0.0)), remaining)
            allocation_values[i] = amount
            remaining -= amount
        solver_name = "Greedy linear optimizer (OR-Tools unavailable)"
        
    results = []
    total_allocated = 0.0
    
    for i, plot in enumerate(plots):
        allocated = allocation_values[i]
        dem = float(plot.get('unconstrained_demand_liters', 0.0))
        area = float(plot.get('area_ha', 1.0))
        deficit = max(0.0, dem - allocated)
        satisfaction_pct = (allocated / dem * 100.0) if dem > 0 else 100.0
        depth_mm = (allocated / (area * 10000.0)) if area > 0 else 0.0
        
        total_allocated += allocated
        results.append({
            "plot_id": plot.get('plot_id', f"Plot-{i+1}"),
            "crop_type": plot.get('crop_type', 'Wheat'),
            "area_ha": area,
            "soil_moisture_pct": plot.get('soil_moisture_pct', 25.0),
            "unconstrained_demand_liters": round(dem, 0),
            "allocated_water_liters": round(allocated, 0),
            "allocated_depth_mm": round(depth_mm, 2),
            "unmet_deficit_liters": round(deficit, 0),
            "demand_satisfaction_pct": round(satisfaction_pct, 1),
            "crop_sensitivity_ky": KY_WATER_STRESS_SENSITIVITY.get(plot.get('crop_type', 'Wheat'), 1.0),
            "priority": plot.get('priority', 3)
        })
        
    unmet_total = max(0.0, total_unconstrained_demand - total_allocated)
    
    # Compare against Proportional Naive Allocation Baseline
    naive_results = []
    prop_factor = min(1.0, total_water_budget_liters / total_unconstrained_demand) if total_unconstrained_demand > 0 else 1.0
    for p in plots:
        dem = float(p.get('unconstrained_demand_liters', 0.0))
        naive_alloc = dem * prop_factor
        naive_results.append({
            "plot_id": p.get('plot_id'),
            "naive_allocated_liters": round(naive_alloc, 0)
        })
        
    return {
        "success": True,
        "solver": solver_name,
        "total_water_budget_liters": total_water_budget_liters,
        "total_unconstrained_demand_liters": round(total_unconstrained_demand, 0),
        "total_allocated_liters": round(total_allocated, 0),
        "total_unmet_deficit_liters": round(unmet_total, 0),
        "overall_satisfaction_pct": round((total_allocated / total_unconstrained_demand * 100.0) if total_unconstrained_demand > 0 else 100.0, 1),
        "plot_allocations": results,
        "naive_baseline_comparison": naive_results
    }
