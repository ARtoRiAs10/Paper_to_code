"""
Advanced analysis example for Calibrated Ski-Rental Algorithm.
Shows calibration optimization, sensitivity analysis, and visualization.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import math

# Try to import matplotlib for plotting
try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("matplotlib not available - skipping plots")

from ski_rental_calibrated import (
    SkiRentalParams,
    CalibratedSkiRental,
    BudgetCalibratedSkiRental,
    simulate_ski_rental,
    SkiRentalStrategy,
)
from analysis import (
    analyze_calibration,
    find_optimal_calibration,
    calibration_sensitivity_analysis,
    generate_cr_heatmap,
    expected_cost_analysis,
    multi_cycle_analysis,
    export_results_to_json,
)


def run_calibration_optimization():
    """Find optimal calibration bounds for a given prediction."""
    print("=" * 60)
    print("CALIBRATION OPTIMIZATION")
    print("=" * 60)
    
    M_i = 100.0
    prediction = 60.0
    confidence = 0.95
    
    # Grid search for optimal theta bounds
    theta_min, theta_max, best_cr = find_optimal_calibration(
        M_i, prediction, confidence, search_grid=30
    )
    
    print(f"Prediction: {prediction}, Confidence: {confidence}")
    print(f"Optimal theta_min: {theta_min:.3f}")
    print(f"Optimal theta_max: {theta_max:.3f}")
    print(f"Best worst-case CR: {best_cr:.4f}")
    
    # Compare with budget-calibrated defaults
    budget_algo = BudgetCalibratedSkiRental(M_i, prediction, confidence)
    default_result = analyze_calibration(M_i, budget_algo.theta_min, budget_algo.theta_max)
    print(f"\nBudget-calibrated defaults:")
    print(f"  theta_min: {budget_algo.theta_min:.3f}, theta_max: {budget_algo.theta_max:.3f}")
    print(f"  Worst-case CR: {default_result.worst_case_cr:.4f}")
    
    return theta_min, theta_max


def run_sensitivity_analysis():
    """Analyze sensitivity of competitive ratio to calibration bounds."""
    print("\n" + "=" * 60)
    print("SENSITIVITY ANALYSIS")
    print("=" * 60)
    
    M_i = 100.0
    true_length = 80.0
    
    results = calibration_sensitivity_analysis(
        M_i, true_length, theta_range=(0.0, 1.0), n_points=30
    )
    
    # Find best and worst configurations
    best_idx = np.argmin(results['worst_case'])
    worst_idx = np.argmax(results['worst_case'])
    
    print(f"True length: {true_length}")
    print(f"\nBest config: theta_min={results['theta_min'][best_idx]:.3f}, "
          f"theta_max={results['theta_max'][best_idx]:.3f}")
    print(f"  Worst-case CR: {results['worst_case'][best_idx]:.4f}")
    print(f"  CR at L={true_length}: {results['cr'][best_idx]:.4f}")
    
    print(f"\nWorst config: theta_min={results['theta_min'][worst_idx]:.3f}, "
          f"theta_max={results['theta_max'][worst_idx]:.3f}")
    print(f"  Worst-case CR: {results['worst_case'][worst_idx]:.4f}")


def run_expected_cost_analysis():
    """Analyze expected download cost as function of work amount."""
    print("\n" + "=" * 60)
    print("EXPECTED COST ANALYSIS")
    print("=" * 60)
    
    M_i = 100.0
    theta_min, theta_max = 0.2, 0.8
    
    cost_data = expected_cost_analysis(M_i, theta_min, theta_max)
    
    print(f"Calibration: theta_min={theta_min}, theta_max={theta_max}")
    print(f"Interval: [{cost_data['lower_bound']:.1f}, {cost_data['upper_bound']:.1f}]")
    print(f"\n{'W':>8} {'Cost':>10} {'Normalized':>12}")
    print("-" * 35)
    
    for W, cost, norm in zip(
        cost_data['W'][::50],
        cost_data['expected_cost'][::50],
        cost_data['normalized_cost'][::50]
    ):
        print(f"{W:>8.1f} {cost:>10.2f} {norm:>12.4f}")


def run_multi_cycle_analysis():
    """Analyze multi-cycle performance."""
    print("\n" + "=" * 60)
    print("MULTI-CYCLE ANALYSIS")
    print("=" * 60)
    
    M_i = 100.0
    theta_min, theta_max = 0.2, 0.8
    
    for n_cycles in [1, 5, 10, 20]:
        result = multi_cycle_analysis(
            M_i, theta_min, theta_max,
            n_cycles=n_cycles,
            W_distribution="uniform"
        )
        print(f"\n{n_cycles} cycles:")
        print(f"  Mean ratio: {result['mean_ratio']:.4f}")
        print(f"  Std ratio:  {result['std_ratio']:.4f}")
        print(f"  95th pctl:  {result['percentile_95_ratio']:.4f}")
        print(f"  99th pctl:  {result['percentile_99_ratio']:.4f}")


def run_strategy_comparison_detailed():
    """Detailed strategy comparison across parameters."""
    print("\n" + "=" * 60)
    print("DETAILED STRATEGY COMPARISON")
    print("=" * 60)
    
    M_i = 100.0
    true_lengths = [10, 30, 50, 70, 100, 150, 200]
    
    # Test different calibrations
    calibrations = [
        (0.0, 1.0, "Classic (0,1)"),
        (0.1, 0.9, "Wide (0.1,0.9)"),
        (0.2, 0.8, "Medium (0.2,0.8)"),
        (0.3, 0.7, "Narrow (0.3,0.7)"),
        (0.4, 0.6, "Tight (0.4,0.6)"),
    ]
    
    for theta_min, theta_max, label in calibrations:
        params = SkiRentalParams(M_i=M_i, theta_min=theta_min, theta_max=theta_max)
        results = simulate_ski_rental(
            SkiRentalStrategy.CALIBRATED,
            M_i, true_lengths, params, n_trials=5000
        )
        
        avg_cr = np.mean([r['mean_ratio'] for r in results.values()])
        print(f"\n{label}: theta=({theta_min}, {theta_max})")
        print(f"  Average CR: {avg_cr:.4f}")
        for L in [30, 70, 150]:
            print(f"  L={L:3d}: CR={results[L]['mean_ratio']:.4f}")


def generate_visualizations():
    """Generate plots for the paper."""
    if not HAS_MPL:
        print("\nSkipping visualizations (matplotlib not available)")
        return
    
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    M_i = 100.0
    
    # 1. Competitive ratio vs theta bounds heatmap
    TM, tM, CR = generate_cr_heatmap(M_i, resolution=40)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Heatmap
    ax = axes[0, 0]
    im = ax.contourf(TM, tM, CR, levels=20, cmap='RdYlBu_r')
    ax.set_xlabel(r'$\theta_{\min}$')
    ax.set_ylabel(r'$\theta_{\max}$')
    ax.set_title('Worst-Case Competitive Ratio')
    plt.colorbar(im, ax=ax)
    
    # CR vs true length for different calibrations
    ax = axes[0, 1]
    Ls = np.linspace(1, 200, 200)
    for theta_min, theta_max, label in [
        (0.0, 1.0, 'Classic'),
        (0.2, 0.8, '$\theta$=(0.2,0.8)'),
        (0.4, 0.6, '$\theta$=(0.4,0.6)'),
    ]:
        params = SkiRentalParams(M_i=M_i, theta_min=theta_min, theta_max=theta_max)
        algo = CalibratedSkiRental(params)
        crs = [algo.competitive_ratio_calibrated(L) for L in Ls]
        ax.plot(Ls, crs, label=label, linewidth=2)
    ax.axvline(M_i, color='k', linestyle='--', alpha=0.5, label='$M_i$')
    ax.set_xlabel('True length L')
    ax.set_ylabel('Competitive Ratio')
    ax.set_title('CR vs True Length')
    ax.legend()
    ax.set_ylim(0, 3)
    
    # Expected cost vs W
    ax = axes[1, 0]
    for theta_min, theta_max, label in [
        (0.0, 1.0, 'Classic'),
        (0.2, 0.8, '$\theta$=(0.2,0.8)'),
        (0.4, 0.6, '$\theta$=(0.4,0.6)'),
    ]:
        cost_data = expected_cost_analysis(M_i, theta_min, theta_max)
        ax.plot(cost_data['W'], cost_data['normalized_cost'], label=label, linewidth=2)
    ax.set_xlabel('Work amount W')
    ax.set_ylabel('Normalized Expected Cost')
    ax.set_title('Expected Download Cost')
    ax.legend()
    
    # PDF comparison
    ax = axes[1, 1]
    xs = np.linspace(0, M_i, 200)
    for theta_min, theta_max, label in [
        (0.0, 1.0, 'Classic'),
        (0.2, 0.8, '$\theta$=(0.2,0.8)'),
        (0.4, 0.6, '$\theta$=(0.4,0.6)'),
    ]:
        params = SkiRentalParams(M_i=M_i, theta_min=theta_min, theta_max=theta_max)
        algo = CalibratedSkiRental(params)
        pdfs = [algo.pdf(x) for x in xs]
        ax.plot(xs, pdfs, label=label, linewidth=2)
    ax.set_xlabel('Threshold x')
    ax.set_ylabel('Density')
    ax.set_title('Calibrated PDFs')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('ski_rental_analysis.png', dpi=150)
    print("Saved: ski_rental_analysis.png")
    plt.close()


def main():
    print("ADVANCED ANALYSIS FOR CALIBRATED SKI-RENTAL")
    
    run_calibration_optimization()
    run_sensitivity_analysis()
    run_expected_cost_analysis()
    run_multi_cycle_analysis()
    run_strategy_comparison_detailed()
    generate_visualizations()
    
    print("\n" + "=" * 60)
    print("EXPORTING RESULTS")
    print("=" * 60)
    print("Run complete. Check ski_rental_analysis.png for plots.")


if __name__ == "__main__":
    main()