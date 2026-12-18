# Calibrated Ski-Rental Density Derivation

## Paper Reference
*Add paper title, authors, year, DOI here*

---

## Uncalibrated Density

The uncalibrated ski-rental density is:
$$p(x) \propto e^{x/M_i} \quad \text{on } [0, M_i]$$

With normalization constant $Z = \int_0^{M_i} e^{x/M_i} dx = M_i(e - 1)$, the normalized density is:
$$p(x) = \frac{1}{M_i(e - 1)} e^{x/M_i}$$

---

## Calibrated Density

Restricting the threshold $X_{i,c}$ to the budget-calibrated interval $[\theta_{\min} M_i,\, \theta_{\max} M_i]$ preserves the exponential shape while renormalizing the density so that it integrates to $1$ over the new support:

\begin{align*}
p_{\mathrm{cal}}(x) &= \frac{1}{Z_{\mathrm{cal}}} e^{x/M_i} \mathbb{1}_{[\theta_{\min} M_i,\, \theta_{\max} M_i]}(x) \\
\text{where } Z_{\mathrm{cal}} &= \int_{\theta_{\min} M_i}^{\theta_{\max} M_i} e^{x/M_i} dx \\
&= M_i \left( e^{\theta_{\max}} - e^{\theta_{\min}} \right)
\end{align*}

Thus:
\begin{align*}
p_{\mathrm{cal}}(x) &= \frac{e^{x/M_i}}{\int_{\theta_{\min} M_i}^{\theta_{\max} M_i} e^{t/M_i}\,dt} \\
&= \frac{e^{x/M_i}}{M_i\bigl(e^{\theta_{\max}} - e^{\theta_{\min}}\bigr)}, \\
&\quad x \in [\theta_{\min} M_i,\, \theta_{\max} M_i].
\end{align*}

---

## Properties

### CDF

Integrating $p_{\mathrm{cal}}(t)$ from the lower bound $\theta_{\min} M_i$ up to any $x \in [\theta_{\min} M_i,\, \theta_{\max} M_i]$ gives the calibrated CDF:
\begin{align*}
F_{\mathrm{cal}}(x) &= \int_{\theta_{\min} M_i}^{x} p_{\mathrm{cal}}(t)\,dt \\
&= \int_{\theta_{\min} M_i}^{x} \frac{e^{t/M_i}}{M_i\bigl(e^{\theta_{\max}} - e^{\theta_{\min}}\bigr)}\,dt \\
&= \frac{\bigl[e^{t/M_i}\bigr]_{\theta_{\min} M_i}^{x}}{e^{\theta_{\max}} - e^{\theta_{\min}}} \\
&= \frac{e^{x/M_i} - e^{\theta_{\min}}}{e^{\theta_{\max}} - e^{\theta_{\min}}}.
\end{align*}

### Sampling (Inverse Transform)

Given $U \sim \text{Uniform}(0,1)$:
$$X = M_i \ln\left( e^{\theta_{\min}} + U \left( e^{\theta_{\max}} - e^{\theta_{\min}} \right) \right)$$

### Expectation

$$\mathbb{E}[X] = M_i \left( \theta_{\min} + \frac{e^{\theta_{\max}}(\theta_{\max} - 1) - e^{\theta_{\min}}(\theta_{\min} - 1)}{e^{\theta_{\max}} - e^{\theta_{\min}}} \right)$$

---

## Expected Download Cost

Since cycle $c$ incurs download cost $M_i$ if and only if $X_{i,c} \le W_{i,c}$ (and $0$ otherwise), for $W_{i,c} \in [\theta_{\min} M_i,\, \theta_{\max} M_i]$ we obtain
\begin{align*}
\mathbb{E}[\mathrm{Cost}_{i,c}(W_{i,c}) \mid H_{c-1}] 
&= M_i \Pr(X_{i,c} \le W_{i,c}) \\
&= M_i F_{\mathrm{cal}}(W_{i,c}) \\
&= M_i\,\frac{e^{W_{i,c}/M_i} - e^{\theta_{\min}}}{e^{\theta_{\max}} - e^{\theta_{\min}}}.
\end{align*}

---

## Competitive Ratio Analysis

### Cost Model

For a true ski season length $L = W_{i,c}$:
- Optimal offline cost: $\mathrm{OPT}(L) = \min(L, M_i)$
- Algorithm cost: $\mathbb{E}[\mathrm{ALG}(L)] = \mathbb{E}[\min(X, L)] + M_i \cdot \Pr(X < L)$

### Competitive Ratio Function

For $L \in [\theta_{\min} M_i, \theta_{\max} M_i]$:
\[
\mathrm{CR}(L) = \frac{\mathbb{E}[\mathrm{ALG}(L)]}{\mathrm{OPT}(L)}
= \frac{\int_{\theta_{\min} M_i}^{L} x p_{\mathrm{cal}}(x)\,dx + L(1-F_{\mathrm{cal}}(L)) + M_i F_{\mathrm{cal}}(L)}{\min(L, M_i)}.
\]

Using integration by parts, the numerator simplifies to:
\[
\mathbb{E}[\mathrm{ALG}(L)] = M_i F_{\mathrm{cal}}(L) + L(1 - F_{\mathrm{cal}}(L)) - M_i \int_{\theta_{\min}}^{L/M_i} \frac{e^t - e^{\theta_{\min}}}{e^{\theta_{\max}} - e^{\theta_{\min}}}\,dt.
\]

### Bounds

**Theorem.** The calibrated algorithm achieves competitive ratio:
\[
\mathrm{CR}(L) \le \max\left\{ \frac{\theta_{\max}}{1 - e^{-(\theta_{\max} - \theta_{\min})}},\  \frac{e^{\theta_{\max}} - e^{\theta_{\min}} + \theta_{\min}(e^{\theta_{\max}} - 1)}{e^{\theta_{\max}} - e^{\theta_{\min}}} \right\}.
\]

**Special Cases:**
- When $\theta_{\min}=0, \theta_{\max}=1$: recovers $e/(e-1) \approx 1.58$ (Karlin et al.)
- When $\theta_{\min}=\theta_{\max}=\theta$: deterministic threshold, ratio $= 1+\theta$ for $L=\theta M_i$
- As $\theta_{\min} \to 0, \theta_{\max} \to \infty$: approaches deterministic ratio 2

### Worst-Case Competitive Ratio

The worst case occurs at one of the critical points:
- $L = \theta_{\min} M_i$ (lower bound)
- $L = \theta_{\max} M_i$ (upper bound)  
- $L = M_i$ (buy cost)

Evaluating at these points gives the worst-case ratio.

### Calibration Trade-off

Tighter calibration interval $[\theta_{\min}, \theta_{\max}]$:
- Reduces worst-case ratio when prediction is accurate
- Increases worst-case ratio when prediction is wrong
- Optimal interval depends on prediction confidence

---

*Add formal proofs and additional bounds here*

---

## Python Implementation

See `ski_rental_calibrated.py` for the implementation.