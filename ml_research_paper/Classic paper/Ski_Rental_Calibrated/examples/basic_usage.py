"""
Basic usage example for Calibrated Ski-Rental Algorithm.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import math

from ski_rental_calibrated import (
    SkiRentalParams,
    CalibratedSkiRental,
    BudgetCalibratedSkiRental,
    SkiRentalStrategy,
    simulate_ski_rental,
    compare_strategies,
)


def main():
    print("=" * 60)
    print("CALIBRATED SKI-RENTAL ALGORITHM - BASIC USAGE")
    print("=" * 60)
    
    # ============================================================
    # 1. Basic calibrated algorithm
    # ============================================================
    print("\n1. BASIC CALIBRATED ALGORITHM")
    print("-" * 40)
    
    M_i = 100.0  # Buying cost (rental = $1/day)
    params = SkiRentalParams(M_i=M_i, theta_min=0.2, theta_max=0.8)
    algo = CalibratedSkiRental(params)
    
    print(f"M_i (buy cost): ${M_i}")
    print(f"Calibration interval: [{algo.lower_bound:.1f}, {algo.upper_bound:.1f}] days")
    print(f"Expected threshold E[X]: {algo.expectation():.2f} days")
    print(f"Variance: {algo.variance():.2f}")
    
    # Sample thresholds for multiple ski seasons
    thresholds = algo.sample(5)
    print(f"\nSample thresholds for 5 seasons: {thresholds}")
    
    # Probability of buying by day 50
    prob_buy_50 = algo.cdf(50.0)
    print(f"P(buy by day 50): {prob_buy_50:.3f}")
    
    # ============================================================
    # 2. Competitive ratio analysis
    # ============================================================
    print("\n2. COMPETITIVE RATIO ANALYSIS")
    print("-" * 40)
    
    for true_length in [15, 30, 50, 75, 100, 150]:
        cr = algo.competitive_ratio_calibrated(true_length)
        optimal = min(true_length, M_i)
        expected_cost = cr * optimal
        print(f"True length L={true_length:3d}: CR={cr:.4f}, "
              f"Expected cost=${expected_cost:.2f}, Optimal=${optimal:.2f}")
    
    print(f"\nWorst-case competitive ratio: {algo.worst_case_competitive_ratio():.4f}")
    
    # ============================================================
    # 3. Budget-calibrated variant (auto from prediction)
    # ============================================================
    print("\n3. BUDGET-CALIBRATED FROM PREDICTION")
    print("-" * 40)
    
    prediction = 60.0  # Predicted season length
    confidence = 0.90  # 90% confident
    
    budget_algo = BudgetCalibratedSkiRental(
        M_i=M_i,
        prediction=prediction,
        confidence=confidence,
        min_factor=0.1,
        max_factor=2.0
    )
    
    print(f"Prediction: {prediction} days")
    print(f"Confidence: {confidence*100}%")
    print(f"Auto-calibrated interval: [{budget_algo.theta_min:.3f}, {budget_algo.theta_max:.3f}]")
    print(f"  -> [{budget_algo.lower_bound:.1f}, {budget_algo.upper_bound:.1f}] days")
    print(f"Expected threshold: {budget_algo.expectation():.2f} days")
    
    # ============================================================
    # 4. Strategy comparison
    # ============================================================
    print("\n4. STRATEGY COMPARISON")
    print("-" * 40)
    
    true_lengths = [20, 40, 60, 80, 100, 120, 150]
    comparison = compare_strategies(M_i=M_i, true_lengths=true_lengths, params=params)
    
    print(f"{'Strategy':<25} {'Avg CR':>8} {'Max CR':>8}")
    print("-" * 45)
    for strat_name, results in comparison.items():
        avg_cr = np.mean([r['mean_ratio'] for r in results.values()])
        max_cr = max(r['max_ratio'] for r in results.values())
        print(f"{strat_name:<25} {avg_cr:>8.4f} {max_cr:>8.4f}")
    
    # ============================================================
    # 5. Decision making (online algorithm)
    # ============================================================
    print("\n5. ONLINE DECISION MAKING")
    print("-" * 40)
    
    # Simulate a ski season where we decide each day whether to buy
    rng = np.random.default_rng(42)
    true_season_length = 45  # Unknown to algorithm
    
    # Algorithm samples a threshold at start of season
    threshold = algo.reset_threshold(rng)
    print(f"Season starts. Algorithm threshold: {threshold:.1f} days")
    print(f"True season length: {true_season_length} days (unknown)")
    
    total_rental_cost = 0
    bought = False
    
    for day in range(1, true_season_length + 1):
        if not bought and algo.should_buy(day, rng):
            print(f"  Day {day}: BUY skis for ${M_i}")
            total_rental_cost += M_i
            bought = True
        elif not bought:
            total_rental_cost += 1  # Rent for $1
            if day <= 5 or day >= true_season_length - 2:
                print(f"  Day {day}: Rent ($1), total so far: ${total_rental_cost}")
    
    optimal_cost = min(true_season_length, M_i)
    print(f"\nAlgorithm cost: ${total_rental_cost}")
    print(f"Optimal cost: ${optimal_cost}")
    print(f"Competitive ratio: {total_rental_cost / optimal_cost:.4f}")


if __name__ == "__main__":
    main()