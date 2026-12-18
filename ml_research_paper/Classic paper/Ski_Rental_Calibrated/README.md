# Calibrated Ski-Rental Algorithm

## Paper Reference
**Title:** [Add paper title]  
**Authors:** [Add authors]  
**Year:** [Add year]  
**Venue:** [Add conference/journal]  
**DOI/arXiv:** [Add link]

---

## Problem Description

The ski-rental problem is a classic online algorithm problem:
- Rent skis for $1/day or buy for $M_i$
- Ski season length $L$ is unknown in advance
- Goal: Minimize competitive ratio vs. optimal offline algorithm

### Classic Results
| Algorithm | Competitive Ratio |
|-----------|-------------------|
| Deterministic (buy at $M_i$) | 2 |
| Randomized (Karlin et al.) | $e/(e-1) \approx 1.58$ |

---

## This Implementation: Budget-Calibrated Ski Rental

Extends the randomized algorithm by restricting the threshold distribution to a calibrated interval $[\theta_{\min} M_i, \theta_{\max} M_i]$ based on:
- Predictions of ski season length
- Confidence intervals
- Budget constraints

### Key Features
1. **Calibrated density**: $p_{\mathrm{cal}}(x) \propto e^{x/M_i}$ on $[\theta_{\min} M_i, \theta_{\max} M_i]$
2. **Parameterized by**: $\theta_{\min}, \theta_{\max} \in [0, 1]$
3. **Recovers classics**: $\theta_{\min}=0, \theta_{\max}=1$ → Karlin et al.; $\theta_{\min}=\theta_{\max}$ → deterministic
4. **Includes**: PDF, CDF, sampling, expectation, competitive ratio analysis

---

## Files

| File | Description |
|------|-------------|
| `derivation.md` | Mathematical derivation of calibrated density, CDF, expected cost, competitive ratio |
| `ski_rental_calibrated.py` | Complete Python implementation |
| `test_ski_rental_calibrated.py` | Unit tests (pytest) |
| `analysis.py` | Advanced analysis and visualization |

---

## Quick Start

```python
from ski_rental_calibrated import SkiRentalParams, CalibratedSkiRental, simulate_ski_rental, SkiRentalStrategy

# Calibrated with theta in [0.2, 0.8]
params = SkiRentalParams(M_i=100.0, theta_min=0.2, theta_max=0.8)
algo = CalibratedSkiRental(params)

# Sample thresholds
thresholds = algo.sample(1000)

# Compute competitive ratio for true length L=75
cr = algo.competitive_ratio_calibrated(75.0)
print(f"Competitive ratio: {cr:.4f}")

# Compare all strategies
comparison = simulate_ski_rental(...)
```

---

## Running Tests

```bash
cd "ml_research_paper/Classic paper/Ski_Rental_Calibrated/"
pytest test_ski_rental_calibrated.py -v
```

---

## Key Formulas

### Calibrated PDF
$$p_{\mathrm{cal}}(x) = \frac{e^{x/M_i}}{M_i(e^{\theta_{\max}} - e^{\theta_{\min}})}, \quad x \in [\theta_{\min} M_i, \theta_{\max} M_i]$$

### Calibrated CDF
$$F_{\mathrm{cal}}(x) = \frac{e^{x/M_i} - e^{\theta_{\min}}}{e^{\theta_{\max}} - e^{\theta_{\min}}}$$

### Sampling (Inverse Transform)
$$X = M_i \ln\left( e^{\theta_{\min}} + U (e^{\theta_{\max}} - e^{\theta_{\min}}) \right), \quad U \sim \text{Uniform}(0,1)$$

### Expected Cost Given $W_{i,c}$
$$\mathbb{E}[\text{Cost} \mid W_{i,c}] = M_i \frac{e^{W_{i,c}/M_i} - e^{\theta_{\min}}}{e^{\theta_{\max}} - e^{\theta_{\min}}}$$

---

## Competitive Ratio Bounds

The worst-case competitive ratio is:
$$\mathrm{CR}^* = \max_{L \in \{\theta_{\min} M_i, \theta_{\max} M_i, M_i\}} \mathrm{CR}(L)$$

For $\theta_{\min}=0, \theta_{\max}=1$: recovers $e/(e-1) \approx 1.58$.

---

## Extension: BudgetCalibratedSkiRental

Automatically derives $\theta_{\min}, \theta_{\max}$ from:
- Prediction $\hat{L}$ of ski season length
- Confidence level (e.g., 95%)
- Min/max factor constraints

```python
from ski_rental_calibrated import BudgetCalibratedSkiRental

algo = BudgetCalibratedSkiRental(
    M_i=100.0,
    prediction=60.0,      # Predicted season length
    confidence=0.95,      # 95% confidence
    min_factor=0.1,       # Minimum theta
    max_factor=2.0        # Maximum theta
)
```

---

## Citation

If you use this implementation, please cite:
```
[Add citation format]
```