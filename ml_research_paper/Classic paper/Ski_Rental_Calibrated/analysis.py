"""
Advanced analysis and visualization for Calibrated Ski-Rental Algorithm.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import numpy as np
import math
import json

from ski_rental_calibrated import (
    SkiRentalParams,
    CalibratedSkiRental,
    BudgetCalibratedSkiRental,
    SkiRentalStrategy,
    simulate_ski_rental,
    compare_strategies,
)


@dataclass
class AnalysisResult:
    """Container for analysis results."""
    theta_min: float
    theta_max: float
    M_i: float
    worst_case_cr: float
    avg_cr_over_range: float
    cr_at_M_i: float
    cr_at_lower: float
    cr_at_upper: float


def analyze_calibration(
    M_i: float,
    theta_min: float,
    theta_max: float,
    L_range: Optional[Tuple[float, float]] = None,
    n_points: int = 1000
) -> AnalysisResult:
    """
    Comprehensive analysis of a calibrated configuration.
    
    Args:
        M_i: Buying cost
        theta_min: Lower bound factor
        theta_max: Upper bound factor
        L_range: Range of true lengths to analyze (default: [0.01*M_i, 2*M_i])
        n_points: Number of evaluation points
    
    Returns:
        AnalysisResult with competitive ratio statistics
    """
    params = SkiRentalParams(M_i=M_i, theta_min=theta_min, theta_max=theta_max)
    algo = CalibratedSkiRental(params)
    
    if L_range is None:
        L_range = (0.01 * M_i, 2.0 * M_i)  # Avoid L=0
    
    Ls = np.linspace(L_range[0], L_range[1], n_points)
    crs = [algo.competitive_ratio_calibrated(float(L)) for L in Ls]
    
    # Critical points
    cr_lower = algo.competitive_ratio_calibrated(algo.lower_bound)
    cr_upper = algo.competitive_ratio_calibrated(algo.upper_bound)
    cr_M_i = algo.competitive_ratio_calibrated(M_i)
    
    worst_case = max(cr_lower, cr_upper, cr_M_i)
    avg_cr = np.mean(crs)
    
    return AnalysisResult(
        theta_min=theta_min,
        theta_max=theta_max,
        M_i=M_i,
        worst_case_cr=worst_case,
        avg_cr_over_range=avg_cr,
        cr_at_M_i=cr_M_i,
        cr_at_lower=cr_lower,
        cr_at_upper=cr_upper,
    )


def find_optimal_calibration(
    M_i: float,
    prediction: float,
    confidence: float = 0.95,
    search_grid: int = 50
) -> Tuple[float, float, float]:
    """
    Find optimal theta_min, theta_max for a given prediction and confidence.
    
    Uses the BudgetCalibratedSkiRental heuristic as starting point
    and searches locally for better worst-case CR.
    """
    # Start with budget-calibrated bounds
    base_algo = BudgetCalibratedSkiRental(
        M_i=M_i,
        prediction=prediction,
        confidence=confidence,
        min_factor=0.01,
        max_factor=3.0
    )
    
    theta_min_start = base_algo.theta_min
    theta_max_start = base_algo.theta_max
    
    # Search around the initial bounds
    best_cr = float('inf')
    best_theta_min = theta_min_start
    best_theta_max = theta_max_start
    
    # Grid search
    delta = 0.1
    for tm in np.linspace(max(0, theta_min_start - delta), theta_min_start + delta, search_grid):
        for tM in np.linspace(theta_max_start - delta, min(3.0, theta_max_start + delta), search_grid):
            if tm >= tM:
                continue
            result = analyze_calibration(M_i, tm, tM)
            if result.worst_case_cr < best_cr:
                best_cr = result.worst_case_cr
                best_theta_min = tm
                best_theta_max = tM
    
    return best_theta_min, best_theta_max, best_cr


def calibration_sensitivity_analysis(
    M_i: float,
    true_length: float,
    theta_range: Tuple[float, float] = (0.0, 1.0),
    n_points: int = 50
) -> Dict[str, List[float]]:
    """
    Analyze how competitive ratio changes with calibration bounds.
    
    Returns dict with theta_min, theta_max, and CR values.
    """
    theta_mins = np.linspace(theta_range[0], theta_range[1] - 0.01, n_points)
    results = {
        'theta_min': [],
        'theta_max': [],
        'cr': [],
        'worst_case': []
    }
    
    for tm in theta_mins:
        for tM in np.linspace(tm + 0.01, theta_range[1], n_points):
            result = analyze_calibration(M_i, tm, tM, L_range=(0, true_length * 2))
            results['theta_min'].append(tm)
            results['theta_max'].append(tM)
            results['cr'].append(result.cr_at_M_i if true_length >= M_i else result.cr_at_upper)
            results['worst_case'].append(result.worst_case_cr)
    
    return results


def generate_cr_heatmap(
    M_i: float,
    theta_min_range: Tuple[float, float] = (0.0, 0.5),
    theta_max_range: Tuple[float, float] = (0.5, 1.0),
    resolution: int = 30
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate heatmap data for competitive ratio vs theta_min, theta_max.
    
    Returns:
        (theta_min_grid, theta_max_grid, worst_case_cr_grid)
    """
    theta_mins = np.linspace(theta_min_range[0], theta_min_range[1], resolution)
    theta_maxs = np.linspace(theta_max_range[0], theta_max_range[1], resolution)
    
    TM_grid, tM_grid = np.meshgrid(theta_mins, theta_maxs)
    CR = np.full_like(TM_grid, np.nan)
    
    for i in range(resolution):
        for j in range(resolution):
            tm = TM_grid[i, j]
            tM_val = tM_grid[i, j]
            if tm < tM_val:
                result = analyze_calibration(M_i, tm, tM_val)
                CR[i, j] = result.worst_case_cr
    
    return TM_grid, tM_grid, CR


def expected_cost_analysis(
    M_i: float,
    theta_min: float,
    theta_max: float,
    W_range: Tuple[float, float] = None
) -> Dict[str, np.ndarray]:
    """
    Analyze expected download cost as function of W (work amount).
    """
    params = SkiRentalParams(M_i=M_i, theta_min=theta_min, theta_max=theta_max)
    algo = CalibratedSkiRental(params)
    
    if W_range is None:
        W_range = (0.0, 2.0 * M_i)
    
    Ws = np.linspace(W_range[0], W_range[1], 500)
    
    # Expected cost formula: M_i * F_cal(W) for W in [theta_min*M_i, theta_max*M_i]
    costs = []
    for W in Ws:
        if W <= algo.lower_bound:
            cost = 0.0
        elif W >= algo.upper_bound:
            cost = float(M_i)
        else:
            cost = M_i * algo.cdf(W)
        costs.append(cost)
    
    return {
        'W': Ws,
        'expected_cost': np.array(costs),
        'normalized_cost': np.array(costs) / M_i,
        'lower_bound': algo.lower_bound,
        'upper_bound': algo.upper_bound,
    }


def multi_cycle_analysis(
    M_i: float,
    theta_min: float,
    theta_max: float,
    n_cycles: int = 10,
    W_distribution: str = "uniform",
    rng: Optional[np.random.Generator] = None
) -> Dict[str, float]:
    """
    Analyze expected total cost over multiple cycles.
    
    Args:
        M_i: Buying cost
        theta_min, theta_max: Calibration bounds
        n_cycles: Number of cycles to simulate
        W_distribution: Distribution of W_i,c ("uniform", "exponential", "bimodal")
        rng: Random number generator
    
    Returns:
        Statistics over multiple cycles
    """
    if rng is None:
        rng = np.random.default_rng()
    
    params = SkiRentalParams(M_i=M_i, theta_min=theta_min, theta_max=theta_max)
    algo = CalibratedSkiRental(params)
    
    total_costs = []
    total_optimal = []
    
    for _ in range(10000):  # Monte Carlo trials
        cycle_costs = 0.0
        cycle_optimal = 0.0
        
        for _ in range(n_cycles):
            # Sample W from distribution
            if W_distribution == "uniform":
                W = rng.uniform(0.01 * M_i, 2 * M_i)
            elif W_distribution == "exponential":
                W = max(rng.exponential(M_i), 0.01 * M_i)
            elif W_distribution == "bimodal":
                W = rng.choice([
                    rng.uniform(0.01 * M_i, 0.5 * M_i),
                    rng.uniform(1.5 * M_i, 2.5 * M_i)
                ])
            else:
                W = rng.uniform(0.01 * M_i, 2 * M_i)
            
            # Algorithm cost (ski rental model)
            L = W
            p_buy = algo.cdf(L)
            
            if L <= algo.lower_bound:
                expected_cost = algo.expectation() + algo.M_i
            elif L >= algo.upper_bound:
                expected_cost = L
            else:
                e_x_given_buy = algo._expected_cost_given_buy(L)
                expected_cost = (e_x_given_buy + algo.M_i) * p_buy + L * (1 - p_buy)
            
            # Optimal cost
            optimal = min(L, M_i)
            
            cycle_costs += expected_cost
            cycle_optimal += optimal
        
        total_costs.append(cycle_costs)
        total_optimal.append(cycle_optimal)
    
    total_costs = np.array(total_costs)
    total_optimal = np.array(total_optimal)
    ratios = total_costs / total_optimal
    
    return {
        'mean_total_cost': float(np.mean(total_costs)),
        'std_total_cost': float(np.std(total_costs)),
        'mean_total_optimal': float(np.mean(total_optimal)),
        'mean_ratio': float(np.mean(ratios)),
        'std_ratio': float(np.std(ratios)),
        'max_ratio': float(np.max(ratios)),
        'percentile_95_ratio': float(np.percentile(ratios, 95)),
        'percentile_99_ratio': float(np.percentile(ratios, 99)),
    }


def export_results_to_json(
    results: dict,
    filepath: str
) -> None:
    """Export analysis results to JSON."""
    # Convert numpy types to Python types
    def convert(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj
    
    with open(filepath, 'w') as f:
        json.dump(convert(results), f, indent=2)


# ==================== Example Usage ====================

if __name__ == "__main__":
    M_i = 100.0
    
    print("=== Single Configuration Analysis ===")
    result = analyze_calibration(M_i, 0.2, 0.8)
    print(f"theta_min={result.theta_min}, theta_max={result.theta_max}")
    print(f"Worst-case CR: {result.worst_case_cr:.4f}")
    print(f"Avg CR over [0, 2M]: {result.avg_cr_over_range:.4f}")
    print(f"CR at M_i: {result.cr_at_M_i:.4f}")
    print(f"CR at lower: {result.cr_at_lower:.4f}")
    print(f"CR at upper: {result.cr_at_upper:.4f}")
    print()
    
    print("=== Optimal Calibration Search ===")
    opt_tmin, opt_tmax, opt_cr = find_optimal_calibration(M_i, prediction=60.0, confidence=0.9)
    print(f"Optimal theta_min: {opt_tmin:.3f}")
    print(f"Optimal theta_max: {opt_tmax:.3f}")
    print(f"Best worst-case CR: {opt_cr:.4f}")
    print()
    
    print("=== Expected Cost Analysis ===")
    cost_data = expected_cost_analysis(M_i, 0.2, 0.8)
    print(f"Cost at W=0: {cost_data['expected_cost'][0]:.2f}")
    print(f"Cost at W=M_i: {cost_data['expected_cost'][250]:.2f}")
    print(f"Cost at W=2M_i: {cost_data['expected_cost'][-1]:.2f}")
    print()
    
    print("=== Multi-Cycle Analysis ===")
    mc_result = multi_cycle_analysis(M_i, 0.2, 0.8, n_cycles=10, W_distribution="uniform")
    print(f"Mean ratio over 10 cycles: {mc_result['mean_ratio']:.4f}")
    print(f"95th percentile: {mc_result['percentile_95_ratio']:.4f}")
    print(f"99th percentile: {mc_result['percentile_99_ratio']:.4f}")