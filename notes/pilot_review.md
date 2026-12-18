# Review of the pilot code (bracket_mcmc_pilot.zip), 18 Dec 2026

There is no GitHub repository for this paper yet. Your GitHub account has
`pinn-aposteriori-bounds`, `bayesian-pinn-inversion`, `neural-operator-benchmarks`
and others, but nothing named like `bracket_mcmc`. So this review covers the only
code that exists: the 8 Python files and 5 JSON results in the zip.

Labels: **[bug]** wrong or breaks a claim; **[gap]** missing for a paper;
**[ok]** checked and correct as far as I can see.

## 1. What is correct

- **[ok] Spectral lower bound.** Every edge weight is a mean of cell values,
  so it is at least a_min(theta). Hence A_theta >= a_min * L in the Loewner order,
  where L is the a = 1 five-point matrix. That makes mu = a_min a valid lower
  bound for the spectrum of L^{-1} A_theta, which the Gauss-Radau upper bound needs.
- **[ok] Preconditioner.** `Pinv` diagonalises L with the discrete sine transform,
  with eigenvalues 2 - 2cos(pi j / n). It matches the stencil in `Amul`.
- **[ok] Output constant.** |Gamma^{-1/2} K e| <= sqrt(lambda_max(K L^{-1} K^T)) / sigma
  * |e|_L <= (cP / sqrt(a_min)) |e|_A. Measured slack is about 1.82 (cases A and B).
- **[ok] Bracket.** |r_true - r_N| <= eps gives
  0.5 max(r_N - eps, 0)^2 <= Phi <= 0.5 (r_N + eps)^2. Matches the project rule.
- **[ok] Same random numbers.** All chains use `default_rng(1)` for proposals and
  uniforms, so "same decisions as the FE chain" is a meaningful test.

## 2. Problems that block a paper

1. **[bug] The stall fallback is not exact.** In `mc.py::run`, after 400 refinements
   the step is rejected (`A=False; viol+=1`). A rejection that the FE chain would
   have accepted breaks Lemma 1. The fallback must be a direct FE solve, and the
   code must count how often it happens. (`mc3.py` raises an error instead, which is
   safe but not usable in long runs.)
2. **[gap] Exactness holds only in exact arithmetic.** The README says so. In
   floating point, CG loses orthogonality, and the Gauss-Radau bound is known to be
   a bound only in exact arithmetic (Strakos and Tichy; Meurant; verify). A referee
   will ask. Options: (a) add a final check of the bracket with an explicitly
   computed residual and a rounding margin; (b) state Lemma 1 for exact arithmetic
   and show numerically that the margin is never close; (c) both. You must choose.
3. **[gap] Chains start at the true parameter** (`t = tt.copy()`), with no burn-in.
   This does not affect the decision test, but it biases every posterior and ESS
   number.
4. **[gap] Too few effective samples.** IACT is about 440 (case A) and 780 (case B)
   for 20,000 steps, so ESS is about 25 to 45 per run, from one chain. That is
   too few to compare methods per effective sample. You need several chains,
   R-hat, and longer runs or a better-tuned step size.
5. **[gap] The baseline is not fair yet.** Plain delayed acceptance uses a banded
   direct solve (cost in ms). The bracketed version is counted in PCG iterations.
   The "delayed acceptance, fixed tolerance" entry is an estimate
   (promoted x warm_mean), not a measurement, and eps <= 0.01 is an arbitrary
   tolerance. The "20 to 30% saving" (I recompute 2.51 vs 3.12 and 1.66 vs 2.37
   iterations) compares against that estimate. It needs measured wall-clock time
   per ESS, against DA with a direct solve AND DA with warm-started PCG.
6. **[gap] One mesh (n = 64), d = 16, one surrogate.** Target B needs a mesh
   sequence. The scope says d = 16 to 64 and FNO and DeepONet as well.
7. **[gap] No tests, configs, environment file or git hash** in results. JSON is
   printed to stdout and saved by hand. `mesh.py` rewrites `common.py` as text to
   change n. Global state (`its`) is shared between objects.
8. **[observed] Case C (contrast median about 68)**: effectivity about 4.9 and the
   static delta has median about 24,000. The static bound of the 16 Dec plan is
   useless there; only the refined bracket works. Say this in the paper.

## 3. Novelty (not settled)

My one web search today found nothing that does exactly this, which proves
nothing. Before writing the introduction, check at least these (all "verify"):
Agapiou, Roberts and Vollmer (unbiased Monte Carlo); Solonen et al. (early
rejection); Banterle, Grazian, Lee and Robert (delayed acceptance with
early rejection / prefetching); Christen and Fox (2005); Maclaurin and Adams
(Firefly MC, bound-based exact MCMC); Bardenet, Doucet and Holmes (confidence
samplers); Nguyen, Rozza, Huynh and Patera (2010). The Firefly and confidence
sampler ideas use bounds on the likelihood inside MH; a statistician referee will
name them.

## 4. Order of work I recommend

1. Create the repo, put the pilot in `pilot/` unchanged as a frozen record.
2. Novelty search (stop rule for January 2027).
3. Refactor into a package with tests, keeping the pilot numbers reproducible.
4. Fix the stall fallback; decide the floating-point question.
5. Fair baselines and proper MCMC diagnostics.
6. Mesh sequence, d = 64, FNO/DeepONet (check the 8 GB VRAM budget).
7. Proofs (Lemma 1, Lemma 2, Targets A and B) by you, in parallel.
8. Manuscript only after 2 to 5, since numbers must come from saved files.
