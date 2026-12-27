# Synthetic regime map: where can stochastic correction win? (pre-registered design)

Fixed on 2026-12-19, before any run of this study (decision D-069). It answers the mock
review's concern 3.5: the 10⁴ PDE testbed has fast spectral decay (α ≈ 2.5–6.8, Phase 3), so it
cannot show where, if anywhere, correction beats compression. A change after the first run
needs a decision-log entry that says what changed and why. A timing script (one exact and one
SAA solve per (α, sρ₀) at α ∈ {0.5, 4}) ran before this plan was fixed; it produced no
comparison.

## Instances

- `dtoed.benchmarks.controlled_family(p, n, rng, "poly", α, mu=0, rho0=1)`: rows incoherent,
  singular values σ_j² ∝ j^(−α), scaled to ρ₀ = max_i ‖a_i‖² = 1.
- p = n = 600, so rank F̃ = r = 600.
- α ∈ {0.5, 1, 2, 4}; budgets sρ₀ = s ∈ {10², 10⁴}. That is 8 configurations, one instance each,
  seed `default_rng([7600, i_α, i_s])`.
- A-criterion only.

## Reference and strategies

- **Exact optimum** w*: `optimizers.minimize_simplex` on the exact objective, relative FW gap
  ≤ 10⁻¹⁰, at most 200 iterations.
- **Compression:** truncated SVD of F̃ at k ∈ {0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400,
  500}; the compressed problem solved to relative gap ≤ 10⁻¹⁰. Cost 4(k + 10) (`rsvd`, as P3.5).
- **Deflated shared-probe SAA:** truncated-SVD basis, k ∈ {0, 10, 30, 100, 300}, N ∈ {10, 30, 100,
  300, 1000}, Rademacher probes, seeds {0, 1, 2} (`default_rng([7600, i_α, i_s, k, N, seed])`),
  solved to relative gap ≤ 10⁻⁸, at most 500 iterations. Cost 4(k + 10)·[k > 0] + T(k + N)(γ_k + 1)
  with T ∈ {3, 10}.
- **Solver cost γ_k = 2 n_CG(k)**, three variants, all measured at w*:
  - (U) unpreconditioned CG (relative residual 10⁻⁶, worst of 3 right-hand sides, plus one; the
    same count at every k), as in P3.5;
  - (P) CG with the block preconditioner of rem:precond for the rank-k basis, same rule;
  - (I) ideal solver, γ + 1 = 2.
- **Actual excess** Δ = Φ_A(ŵ) − Φ_A(w*), exact.

## Comparisons

1. **Matched cost, actual excess** (as P3.5's gate2). For each SAA configuration (k, N, T) and
   solver variant, e = median Δ over the 3 seeds and C_SAA its cost; C_comp = the smallest
   compression cost on the grid with excess ≤ e (∞ if none). R = C_comp / C_SAA. Correction wins
   the configuration if R > 1.
2. **A priori certified** (as P3.5's certified curves): compression certifies sρ_k at 4(k + 10);
   SAA certifies 2sρ_k(1 + m(D*))r_N, minimized over k with the smallest certifying N, at the
   costs above. Reported per variant: whether correction is ever cheaper, and Theorem D's R_min
   with the variant's smallest γ.

## Predictions and verdict rules

- **P1 (consistency with Theorem D).** Wherever certified correction is cheaper than certified
  compression (comparison 2), r = 600 > R_min for that variant. This is a check of the code;
  a violation is a bug, not a finding.
- **P2 (fast decay).** At α = 4, for both budgets, compression wins every configuration of
  comparison 1 under variant (P) with T = 3.
- **P3 (slow decay).** At α = 0.5 and s = 10⁴, at least one configuration of comparison 1 is won
  by correction under variant (P) with T = 3. (Our expectation, not a theorem: compression's
  excess falls slowly in k when the tail is flat, while the actual SAA excess is far below its
  certificate.)
- **P4 (monotonicity).** For each budget and variant, the fraction of configurations won by
  correction in comparison 1 (T = 3) is nonincreasing in α.
- Each prediction is reported as holding or failing as stated, with the numbers, whatever the
  outcome.

## Outputs

- `results/p76_regime.{json,npz}`; figure `figures/p76_regime.pdf`: for each (α, s), the best R
  over configurations against T and variant, and a winner map over (α, log₁₀ e).
- Macros `theory/generated/p76_regime.tex`; every number in the paper from them.

## Compute budget

About 90 optimizations per configuration at 2–4 s each at p = 600 (timed), plus 15 CG runs per
configuration: under one core-hour in all. Each configuration caches its result.

## Stopping rules and failure reporting

An optimization that hits its iteration cap is reported with the gap reached, not dropped. A CG
run that does not converge within 10n iterations is reported with its cause.

### Amendment A1 (2026-12-19, D-069 addendum; after a smoke run at p = 80, before the run)

- **What the smoke run showed.** Rank 0 "compression" has a constant objective, so its design is
  arbitrary; the code took the uniform design. With incoherent rows (μ = 0) and flat tails the
  uniform design is nearly optimal, so it beat every SAA configuration at zero cost. That
  compares SAA with doing nothing, not with compression.
- **Changes.** (a) The compression grid starts at k = 5, as in P3.5. The uniform design's excess
  is reported as a separate zero-cost baseline. (b) A coherent family is added: μ ∈ {0, 0.9}
  (`coherent_basis`), so that the design matters; 16 configurations, seeds
  `default_rng([7600, i_μ, i_α, i_s, ...])`. (c) P1–P4 are evaluated for each μ separately.
- The smoke run (p = 80, μ = 0.9, α ∈ {0.5, 4}, s = 10²) is a code test; its numbers are not
  results.

### Erratum E1 (2026-12-19, D-076; after the run)

- The instance description above says σ_j² ∝ j^(−α). The registered code (`controlled_family`
  with `spectrum("poly")`) sets σ_j = j^(−α), so σ_j² = j^(−2α) before scaling. The instances
  that ran are those of the code; the paper states σ_j = j^(−α).
- Variant (P) is registered as "the rank-k basis". The first analysis charged rank k the
  smallest count at any measured rank ≥ k (the rule of p35_precond.py), which is the rank-500
  count. The analysis was redone from the cached runs with the registered rule (D-076).
