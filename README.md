# Fractional-Kernel Gaussian Processes vs. Matern on Financial Time Series

## Motivation

Classical GP kernels (Matern, RBF) assume short-memory covariance decay. Fractional Gaussian noise exhibits long-range dependence controlled by the Hurst parameter H. This repository implements a GP kernel derived from the fGn autocovariance and benchmarks it against the standard Matern kernel on a synthetic financial-like series.

## Method

- **Kernel**: rho(k) = 0.5 * (|k+1|^(2H) - 2|k|^(2H) + |k-1|^(2H)), implemented as a scikit-learn `Kernel` subclass.
- **Baseline**: Matern(nu=1.5) with white noise.
- **Metric**: test MSE and log-marginal-likelihood (LML).

## Results

![Comparison](figures/comparison.png)
- Fractional GP: MSE=0.8524, LML=176.66
- Matern GP: MSE=2.4124, LML=215.28
## Relation to Bachelor's Thesis

This repository is the empirical foundation of my thesis: *"Mathematical modelling of financial processes with Riemann–Liouville fractional differential equations and recurrent neural networks"* (MIPT, 2026).

**What is already done:**
- [x] Fractional GP kernel (based on fGn autocovariance) implemented and benchmarked.
- [x] Residual diagnostics via DFA (Hurst exponent) to verify memory extraction.
- [x] Prototype of Fractional GRU cell (Grünwald–Letnikov memory).

**What remains (thesis timeline):**
- [ ] Train fractional RNN on real MOEX/S&P 500 data.
- [ ] Compare learned alpha with empirical Hurst exponent.
- [ ] Write-up and defense.
## Run

```bash
pip install -r requirements.txt
python benchmark.py
