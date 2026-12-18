"""
Calibrated Ski-Rental Algorithm Implementation.

Paper: [Add paper reference here]

The calibrated ski-rental density restricts the threshold to 
[theta_min * M_i, theta_max * M_i] and renormalizes the exponential density.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Tuple
import numpy as np
import math
from enum import Enum


class SkiRentalStrategy(Enum):
    """Ski rental strategies."""
    DETERMINISTIC = "deterministic"      # Classic 2-competitive
    RANDOMIZED = "randomized"            # e/(e-1) competitive
    CALIBRATED = "calibrated"            # Calibrated with predictions
    CALIBRATED_BUDGET = "calibrated_budget"  # Budget-calibrated interval


@dataclass
class SkiRentalParams:
    """Parameters for ski rental problem."""
    M_i: float                    # Buying cost (rental cost = 1 per day)
    theta_min: float = 0.0        # Lower bound factor
    theta_max: float = 1.0        # Upper bound factor
    prediction: Optional[float] = None  # Predicted ski season length
    
    def __post_init__(self):
        if self.M_i <= 0:
            raise ValueError("M_i must be positive")
        if not (0 <= self.theta_min <= self.theta_max):
            raise ValueError("Require 0 <= theta_min <= theta_max")


class CalibratedSkiRental:
    """
    Calibrated Ski-Rental Algorithm.
    
    The uncalibrated density is p(x) ∝ e^{x/M_i} on [0, M_i].
    The calibrated density restricts to [theta_min * M_i, theta_max * M_i]
    and renormalizes.
    """
    
    def __init__(self, params: SkiRentalParams):
        self.params = params
        self.M_i = params.M_i
        self.theta_min = params.theta_min
        self.theta_max = params.theta_max
        self.lower_bound = self.theta_min * self.M_i
        self.upper_bound = self.theta_max * self.M_i
        
        # Normalization constant
        self.Z_cal = self.M_i * (math.exp(self.theta_max) - math.exp(self.theta_min))
        
    # ==================== Density & CDF ====================
    
    def pdf(self, x: float) -> float:
        """Probability density function of calibrated distribution."""
        if x < self.lower_bound or x > self.upper_bound:
            return 0.0
        return math.exp(x / self.M_i) / self.Z_cal
    
    def cdf(self, x: float) -> float:
        """Cumulative distribution function."""
        if x <= self.lower_bound:
            return 0.0
        if x >= self.upper_bound:
            return 1.0
        return (math.exp(x / self.M_i) - math.exp(self.theta_min)) / \
               (math.exp(self.theta_max) - math.exp(self.theta_min))
    
    def ppf(self, q: float) -> float:
        """Percent point function (inverse CDF) for sampling."""
        if q <= 0:
            return self.lower_bound
        if q >= 1:
            return self.upper_bound
        return self.M_i * math.log(
            math.exp(self.theta_min) + q * (math.exp(self.theta_max) - math.exp(self.theta_min))
        )
    
    # ==================== Sampling ====================
    
    def sample(self, n: int = 1, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Sample thresholds from calibrated distribution."""
        if rng is None:
            rng = np.random.default_rng()
        u = rng.random(n)
        return np.array([self.ppf(ui) for ui in u])
    
    def sample_single(self, rng: Optional[np.random.Generator] = None) -> float:
        """Sample a single threshold."""
        return self.sample(1, rng)[0]
    
    # ==================== Expectation & Moments ====================
    
    def expectation(self) -> float:
        """E[X] under calibrated distribution."""
        num = (math.exp(self.theta_max) * (self.theta_max - 1) - 
               math.exp(self.theta_min) * (self.theta_min - 1))
        den = math.exp(self.theta_max) - math.exp(self.theta_min)
        return self.M_i * num / den
    
    def second_moment(self) -> float:
        """E[X^2] under calibrated distribution."""
        # ∫ x^2 e^{x/M} dx = M^3 e^{x/M} ((x/M)^2 - 2(x/M) + 2)
        a, b = self.theta_min, self.theta_max
        Ma = self.M_i * a
        Mb = self.M_i * b
        
        def moment2(x_over_M):
            return self.M_i**3 * math.exp(x_over_M) * (x_over_M**2 - 2*x_over_M + 2)
        
        integral = moment2(b) - moment2(a)
        return integral / self.Z_cal
    
    def variance(self) -> float:
        """Var[X] under calibrated distribution."""
        return self.second_moment() - self.expectation()**2
    
    # ==================== Competitive Ratio ====================
    
    def competitive_ratio_deterministic(self) -> float:
        """Classic deterministic: buy at M_i, ratio = 2."""
        return 2.0
    
    def competitive_ratio_randomized(self) -> float:
        """Classic randomized (Karlin et al.): ratio = e/(e-1) ≈ 1.58."""
        return math.e / (math.e - 1)
    
    def competitive_ratio_calibrated(self, true_length: float) -> float:
        """
        Competitive ratio for a given true ski season length.
        
        Cost of algorithm: E[min(X, true_length) + M_i * 1_{X < true_length}]
        Cost of optimal: min(true_length, M_i)
        """
        L = true_length
        p_buy = self.cdf(L)
        
        if L <= self.lower_bound:
            # Always buy: X <= lower_bound <= L
            # Cost = X + M_i
            expected_cost = self.expectation() + self.M_i
        elif L >= self.upper_bound:
            # Always rent: X >= upper_bound >= L
            # Cost = L
            expected_cost = L
        else:
            # Mixed case: sometimes buy, sometimes rent
            # Cost = E[X + M_i | X < L] * P(X < L) + L * P(X >= L)
            #      = (E[X | X < L] + M_i) * p_buy + L * (1 - p_buy)
            e_x_given_buy = self._expected_cost_given_buy(L)
            expected_cost = (e_x_given_buy + self.M_i) * p_buy + L * (1 - p_buy)
        
        optimal_cost = min(L, self.M_i)
        return expected_cost / optimal_cost if optimal_cost > 0 else float('inf')
    
    def _expected_cost_given_buy(self, L: float) -> float:
        """E[X | X < L] for L in [lower, upper]."""
        # ∫ x e^{x/M} dx = M^2 e^{x/M} (x/M - 1)
        def integral_x_exp(x):
            return self.M_i**2 * math.exp(x / self.M_i) * (x / self.M_i - 1)
        
        num = integral_x_exp(L) - integral_x_exp(self.lower_bound)
        den = self.Z_cal * self.cdf(L)
        return num / den if den > 0 else self.lower_bound
    
    def worst_case_competitive_ratio(self) -> float:
        """Compute worst-case competitive ratio over all possible true lengths."""
        # Check critical points: lower_bound, upper_bound, M_i
        candidates = [self.lower_bound, self.upper_bound, self.M_i]
        # Also check where derivative changes
        ratios = [self.competitive_ratio_calibrated(L) for L in candidates]
        return max(ratios)
    
    # ==================== Decision Making ====================
    
    def should_buy(self, days_rented: int, rng: Optional[np.random.Generator] = None) -> bool:
        """
        Decide whether to buy on a given day.
        Samples threshold once and compares.
        """
        if not hasattr(self, '_sampled_threshold'):
            self._sampled_threshold = self.sample_single(rng)
        return days_rented >= self._sampled_threshold
    
    def reset_threshold(self, rng: Optional[np.random.Generator] = None) -> float:
        """Resample threshold (for new ski season)."""
        self._sampled_threshold = self.sample_single(rng)
        return self._sampled_threshold


class BudgetCalibratedSkiRental(CalibratedSkiRental):
    """
    Budget-calibrated ski rental where theta_min, theta_max are derived
    from a prediction and confidence interval.
    """
    
    def __init__(self, M_i: float, prediction: float, confidence: float = 0.95,
                 min_factor: float = 0.1, max_factor: float = 2.0):
        """
        Initialize with prediction and confidence.
        
        Args:
            M_i: Buying cost
            prediction: Predicted ski season length
            confidence: Confidence level for interval (e.g., 0.95)
            min_factor: Minimum factor for theta_min
            max_factor: Maximum factor for theta_max
        """
        # Calibrate theta bounds based on prediction
        # Using log-normal or similar calibration
        theta_min = max(min_factor, prediction / M_i * (1 - confidence))
        theta_max = min(max_factor, prediction / M_i * (1 + confidence))
        
        params = SkiRentalParams(
            M_i=M_i,
            theta_min=theta_min,
            theta_max=theta_max,
            prediction=prediction
        )
        super().__init__(params)
        self.prediction = prediction
        self.confidence = confidence


# ==================== Simulation & Analysis ====================

def simulate_ski_rental(
    strategy: SkiRentalStrategy,
    M_i: float,
    true_lengths: List[float],
    params: Optional[SkiRentalParams] = None,
    n_trials: int = 10000,
    rng: Optional[np.random.Generator] = None
) -> dict:
    """
    Simulate ski rental problem for multiple true season lengths.
    
    Returns statistics including average competitive ratio.
    """
    if rng is None:
        rng = np.random.default_rng()
    
    if strategy == SkiRentalStrategy.DETERMINISTIC:
        # Buy at M_i
        thresholds = np.full(n_trials, M_i)
    elif strategy == SkiRentalStrategy.RANDOMIZED:
        # Classic randomized: sample from e^{x/M} / (M(e-1)) on [0, M]
        u = rng.random(n_trials)
        thresholds = M_i * np.log(1 + u * (math.e - 1))
    elif strategy in (SkiRentalStrategy.CALIBRATED, SkiRentalStrategy.CALIBRATED_BUDGET):
        if params is None:
            raise ValueError("params required for calibrated strategies")
        algo = CalibratedSkiRental(params)
        thresholds = algo.sample(n_trials, rng)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    results = {}
    for L in true_lengths:
        # Cost for each trial
        costs = np.minimum(thresholds, L) + M_i * (thresholds < L)
        optimal_costs = np.minimum(L, M_i)
        ratios = costs / optimal_costs
        
        results[L] = {
            'mean_cost': float(np.mean(costs)),
            'mean_ratio': float(np.mean(ratios)),
            'max_ratio': float(np.max(ratios)),
            'std_ratio': float(np.std(ratios)),
            'buy_fraction': float(np.mean(thresholds < L))
        }
    
    return results


def compare_strategies(
    M_i: float = 100.0,
    true_lengths: Optional[List[float]] = None,
    params: Optional[SkiRentalParams] = None
) -> dict:
    """Compare all strategies across true lengths."""
    if true_lengths is None:
        true_lengths = [10, 25, 50, 75, 100, 125, 150, 200]
    
    strategies = [
        SkiRentalStrategy.DETERMINISTIC,
        SkiRentalStrategy.RANDOMIZED,
    ]
    if params:
        strategies.extend([SkiRentalStrategy.CALIBRATED, SkiRentalStrategy.CALIBRATED_BUDGET])
    
    results = {}
    for strat in strategies:
        results[strat.value] = simulate_ski_rental(strat, M_i, true_lengths, params)
    
    return results


# ==================== Example Usage ====================

if __name__ == "__main__":
    # Example: Calibrated ski rental with M_i = 100
    M_i = 100.0
    
    # Calibrated with theta in [0.2, 0.8]
    params = SkiRentalParams(M_i=M_i, theta_min=0.2, theta_max=0.8)
    algo = CalibratedSkiRental(params)
    
    print("=== Calibrated Ski Rental ===")
    print(f"M_i = {M_i}")
    print(f"Interval: [{algo.lower_bound:.1f}, {algo.upper_bound:.1f}]")
    print(f"Normalization Z = {algo.Z_cal:.3f}")
    print(f"E[X] = {algo.expectation():.3f}")
    print(f"Var[X] = {algo.variance():.3f}")
    print()
    
    # Sample some thresholds
    samples = algo.sample(10)
    print(f"Sample thresholds: {samples}")
    print()
    
    # Competitive ratios
    print("=== Competitive Ratios ===")
    for L in [20, 50, 80, 100, 120]:
        cr = algo.competitive_ratio_calibrated(L)
        print(f"L = {L:3d}: CR = {cr:.4f}")
    print(f"Worst-case CR: {algo.worst_case_competitive_ratio():.4f}")
    print()
    
    # Compare strategies
    print("=== Strategy Comparison ===")
    comparison = compare_strategies(M_i=M_i, params=params)
    for strat_name, strat_results in comparison.items():
        avg_ratio = np.mean([r['mean_ratio'] for r in strat_results.values()])
        print(f"{strat_name:20s}: Avg CR = {avg_ratio:.4f}")