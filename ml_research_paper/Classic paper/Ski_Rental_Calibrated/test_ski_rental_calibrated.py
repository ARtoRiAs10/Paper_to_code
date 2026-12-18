"""
Tests for Calibrated Ski-Rental Algorithm.
Run with: pytest test_ski_rental_calibrated.py -v
"""
import pytest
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


class TestSkiRentalParams:
    def test_valid_params(self):
        params = SkiRentalParams(M_i=100.0, theta_min=0.2, theta_max=0.8)
        assert params.M_i == 100.0
        assert params.theta_min == 0.2
        assert params.theta_max == 0.8

    def test_invalid_M_i(self):
        with pytest.raises(ValueError):
            SkiRentalParams(M_i=-1.0)
        with pytest.raises(ValueError):
            SkiRentalParams(M_i=0.0)

    def test_invalid_theta_bounds(self):
        with pytest.raises(ValueError):
            SkiRentalParams(M_i=100.0, theta_min=0.5, theta_max=0.3)
        with pytest.raises(ValueError):
            SkiRentalParams(M_i=100.0, theta_min=-0.1)


class TestCalibratedSkiRental:
    @pytest.fixture
    def algo(self):
        params = SkiRentalParams(M_i=100.0, theta_min=0.2, theta_max=0.8)
        return CalibratedSkiRental(params)

    def test_initialization(self, algo):
        assert algo.M_i == 100.0
        assert algo.theta_min == 0.2
        assert algo.theta_max == 0.8
        assert algo.lower_bound == 20.0
        assert algo.upper_bound == 80.0
        assert algo.Z_cal > 0

    def test_pdf_in_bounds(self, algo):
        # Test at lower bound
        assert algo.pdf(20.0) > 0
        # Test at upper bound
        assert algo.pdf(80.0) > 0
        # Test at middle
        assert algo.pdf(50.0) > 0

    def test_pdf_out_of_bounds(self, algo):
        assert algo.pdf(10.0) == 0.0  # Below lower bound
        assert algo.pdf(90.0) == 0.0  # Above upper bound

    def test_pdf_integrates_to_one(self, algo):
        # Numerical integration
        xs = np.linspace(algo.lower_bound, algo.upper_bound, 10000)
        pdfs = np.array([algo.pdf(x) for x in xs])
        integral = np.trapezoid(pdfs, xs)
        assert abs(integral - 1.0) < 1e-4

    def test_cdf_bounds(self, algo):
        assert algo.cdf(10.0) == 0.0
        assert algo.cdf(90.0) == 1.0
        assert algo.cdf(20.0) == 0.0
        assert algo.cdf(80.0) == 1.0

    def test_cdf_monotonic(self, algo):
        xs = np.linspace(20.0, 80.0, 100)
        cdfs = [algo.cdf(x) for x in xs]
        assert all(cdfs[i] <= cdfs[i+1] for i in range(len(cdfs)-1))

    def test_ppf_inverse_of_cdf(self, algo):
        for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
            x = algo.ppf(q)
            cdf_val = algo.cdf(x)
            assert abs(cdf_val - q) < 1e-10

    def test_ppf_bounds(self, algo):
        assert algo.ppf(0.0) == algo.lower_bound
        assert algo.ppf(1.0) == algo.upper_bound
        assert algo.ppf(-0.1) == algo.lower_bound
        assert algo.ppf(1.1) == algo.upper_bound

    def test_sampling(self, algo):
        rng = np.random.default_rng(42)
        samples = algo.sample(1000, rng)
        assert len(samples) == 1000
        assert all(algo.lower_bound <= s <= algo.upper_bound for s in samples)

    def test_sampling_distribution(self, algo):
        rng = np.random.default_rng(42)
        samples = algo.sample(50000, rng)
        # Check empirical CDF matches theoretical
        for q in [0.25, 0.5, 0.75]:
            empirical = np.mean(samples <= algo.ppf(q))
            assert abs(empirical - q) < 0.02

    def test_expectation(self, algo):
        # For theta_min=0.2, theta_max=0.8, M_i=100
        exp_val = algo.expectation()
        assert 20.0 < exp_val < 80.0
        # Verify against Monte Carlo
        rng = np.random.default_rng(42)
        samples = algo.sample(100000, rng)
        mc_mean = np.mean(samples)
        assert abs(exp_val - mc_mean) < 0.5

    def test_variance(self, algo):
        var = algo.variance()
        assert var > 0
        # Monte Carlo check
        rng = np.random.default_rng(42)
        samples = algo.sample(100000, rng)
        mc_var = np.var(samples)
        assert abs(var - mc_var) < 2.0

    def test_competitive_ratio_deterministic(self, algo):
        assert algo.competitive_ratio_deterministic() == 2.0

    def test_competitive_ratio_randomized(self, algo):
        expected = math.e / (math.e - 1)
        assert abs(algo.competitive_ratio_randomized() - expected) < 1e-10

    def test_competitive_ratio_calibrated_bounds(self, algo):
        # Test at boundaries
        cr_low = algo.competitive_ratio_calibrated(10.0)  # Below lower bound
        cr_high = algo.competitive_ratio_calibrated(90.0)  # Above upper bound
        cr_mid = algo.competitive_ratio_calibrated(50.0)   # In middle
        
        assert cr_low > 0
        assert cr_high > 0
        assert cr_mid > 0

    def test_worst_case_competitive_ratio(self, algo):
        wc = algo.worst_case_competitive_ratio()
        assert wc >= 1.0
        # Should be at least as good as deterministic in worst case
        # (depending on calibration)

    def test_should_buy(self, algo):
        rng = np.random.default_rng(42)
        threshold = algo.reset_threshold(rng)
        # Before threshold
        assert algo.should_buy(math.floor(threshold) - 1, rng) == False
        # At or after threshold
        assert algo.should_buy(math.ceil(threshold), rng) == True
        # Well after threshold
        assert algo.should_buy(math.ceil(threshold) + 1, rng) == True

    def test_uniform_calibration_reduces_to_classic(self):
        """When theta_min=0, theta_max=1, should match classic randomized."""
        params = SkiRentalParams(M_i=100.0, theta_min=0.0, theta_max=1.0)
        algo = CalibratedSkiRental(params)
        
        # CDF at M_i should be 1
        assert abs(algo.cdf(100.0) - 1.0) < 1e-10
        # Expectation should match classic: M_i / (e - 1)
        classic_exp = 100.0 / (math.e - 1)
        assert abs(algo.expectation() - classic_exp) < 1e-6


class TestBudgetCalibratedSkiRental:
    def test_initialization(self):
        algo = BudgetCalibratedSkiRental(M_i=100.0, prediction=50.0, confidence=0.9)
        assert algo.M_i == 100.0
        assert algo.prediction == 50.0
        assert algo.confidence == 0.9
        assert 0 <= algo.theta_min <= algo.theta_max

    def test_bounds_within_factors(self):
        algo = BudgetCalibratedSkiRental(
            M_i=100.0, prediction=50.0, confidence=0.9,
            min_factor=0.1, max_factor=2.0
        )
        assert algo.theta_min >= 0.1
        assert algo.theta_max <= 2.0


class TestSimulation:
    def test_simulate_deterministic(self):
        results = simulate_ski_rental(
            SkiRentalStrategy.DETERMINISTIC,
            M_i=100.0,
            true_lengths=[50.0, 100.0, 150.0],
            n_trials=1000
        )
        assert 50.0 in results
        assert 100.0 in results
        assert 150.0 in results
        for L in results:
            assert 'mean_ratio' in results[L]
            assert 'mean_cost' in results[L]

    def test_simulate_randomized(self):
        results = simulate_ski_rental(
            SkiRentalStrategy.RANDOMIZED,
            M_i=100.0,
            true_lengths=[50.0, 100.0, 150.0],
            n_trials=1000
        )
        # Randomized should have mean ratio <= e/(e-1) ≈ 1.58
        for L in results:
            assert results[L]['mean_ratio'] <= 1.6

    def test_simulate_calibrated(self):
        params = SkiRentalParams(M_i=100.0, theta_min=0.2, theta_max=0.8)
        results = simulate_ski_rental(
            SkiRentalStrategy.CALIBRATED,
            M_i=100.0,
            true_lengths=[50.0, 100.0, 150.0],
            params=params,
            n_trials=1000
        )
        for L in results:
            assert results[L]['mean_ratio'] > 0

    def test_compare_strategies(self):
        params = SkiRentalParams(M_i=100.0, theta_min=0.2, theta_max=0.8)
        comparison = compare_strategies(M_i=100.0, params=params)
        
        assert 'deterministic' in comparison
        assert 'randomized' in comparison
        assert 'calibrated' in comparison
        assert 'calibrated_budget' in comparison


class TestEdgeCases:
    def test_very_small_interval(self):
        params = SkiRentalParams(M_i=100.0, theta_min=0.49, theta_max=0.51)
        algo = CalibratedSkiRental(params)
        assert abs(algo.lower_bound - 49.0) < 1e-6
        assert abs(algo.upper_bound - 51.0) < 1e-6
        # Expectation should be near 50
        assert abs(algo.expectation() - 50.0) < 1.0

    def test_large_M_i(self):
        params = SkiRentalParams(M_i=10000.0, theta_min=0.1, theta_max=0.9)
        algo = CalibratedSkiRental(params)
        assert algo.lower_bound == 1000.0
        assert algo.upper_bound == 9000.0
        samples = algo.sample(100)
        assert all(1000 <= s <= 9000 for s in samples)

    def test_cdf_at_exact_bounds(self):
        params = SkiRentalParams(M_i=100.0, theta_min=0.0, theta_max=1.0)
        algo = CalibratedSkiRental(params)
        assert algo.cdf(0.0) == 0.0
        assert algo.cdf(100.0) == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])