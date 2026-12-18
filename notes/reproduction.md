# Phase 1: reproduction of the pilot

Date: 2026-12-18. Goal: rerun the frozen pilot (`pilot/`) unchanged and compare
with its saved results. No code in `pilot/` was edited. All runs were made in
copies under `scratch/` (not committed).

## Environment

| item | value |
|---|---|
| OS | Ubuntu 26.04.1 LTS on WSL2, kernel 6.6.87.2-microsoft-standard-WSL2 |
| CPU | AMD Ryzen 7 7435HS; WSL2 sees 4 logical CPUs (2 cores x 2 threads) |
| RAM | 9.7 GiB visible to WSL2, 8 GiB swap |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, driver 591.66 (not used: the pilot is CPU only) |
| Python | 3.12.16 (uv-managed CPython), venv `.venv` |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.10.0 |
| BLAS/LAPACK (numpy) | scipy-openblas64 0.3.34.237.2, DYNAMIC_ARCH, built for SkylakeX MAX_THREADS=64 |
| BLAS/LAPACK (scipy) | its own bundled scipy-openblas 0.3.31.dev |
| OpenMP (scikit-learn) | bundled libgomp |
| SIMD (numpy) | baseline X86_V2, found X86_V3, not found X86_V4 / AVX512 |

**Threads.** Every run used
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.
`OPENBLAS_NUM_THREADS` was added because numpy and scipy use OpenBLAS, not MKL.
`threadpoolctl` confirmed 1 thread for both OpenBLAS libraries and for OpenMP.

The pilot's own environment (versions, BLAS, threads, machine) is not recorded
anywhere in `pilot/`. So the comparison below cannot separate "different
machine" from "different library version".

## Commands (all with the thread settings above)

Run directory for case A: `scratch/pilot_run/bracket_mcmc_pilot/`; case B used a
fresh copy, `scratch/pilot_run_caseB/bracket_mcmc_pilot/`. Arguments are the
ones in the pilot README (they equal the ones in the Phase 1 plan).

| case | command | wall time | peak RAM |
|---|---|---|---|
| A | `SS=1 python data.py` | 49 s | 0.17 GB |
| A | `SS=1 python train.py` | 2 min 24 s | 1.6 GB |
| A | `SS=1 python mc3.py 0.05 20000 0.08` | 7 min 57 s | 0.09 GB |
| B | `SS=1 python data.py` | 46 s | 0.17 GB |
| B | `SS=1 python train.py` | 2 min 14 s | 1.7 GB |
| B | `SS=1 python mc3.py 0.01 20000 0.02` | 7 min 3 s | 0.09 GB |

Logs: `scratch/logs/` (not committed). Full tables, environment and exact commands:
`results/reproduction/caseA_2026-12-18_r2.json` and
`results/reproduction/caseB_2026-12-18.json`.
Note: `results/reproduction/caseA_2026-12-18.json` has `git_commit: "HEAD"` because of a report-builder bug (it should be null); `caseA_2026-12-18_r2.json` is the corrected copy, and both files are kept.

## Summary (10 lines)

1. The pilot does **not** reproduce. All seeds are fixed, but the numbers differ (observed numerically).
2. Case A: 16 of 96 keys match, 0 close, 80 DIFFERENT (4 of them are wall times).
3. Case B: 18 of 96 keys match, 0 close, 78 DIFFERENT (4 of them are wall times).
4. Even the plain FE chain differs: acceptance 0.3538 vs 0.34395 (A), 0.2533 vs 0.2426 (B).
5. Every key that matches is an input (SS, noise, beta, NS), a yes/no check, a zero count, an `und0` fraction equal to 1, or `DA_fixed_its` (always null).
6. The checks all hold again: `same = true` for P_w, P_c, PD_w and DAg; 0 stalls; 0 bound violations.
7. Our runs are deterministic: data1.npz and net1.npz are bitwise identical over two runs, and fe.acc repeats exactly.
8. Most likely cause: library version / platform, through the KL basis (non-stable `argsort` with exact ties, eigenvector signs) or a rounding flip in one MH decision. Not confirmed.
9. The tie order alone moves case A fe.acc between 0.3406 and 0.3538; neither tested order gives 0.34395.
10. Consequence: no pilot number may be cited. The pilot never recorded its environment, so exact reproduction may be impossible.

## Surrogate (PCA-Net), new run only

The pilot saved no surrogate errors (its README says they came from printed output),
so there is nothing to compare. New values, identical in both runs: POD energy
lost 3.16e-4; relative energy error on test samples 5000-5499, median 0.0413,
95% 0.121; relative observation error median 0.0135, 95% 0.0379; final training
loss 7.23e-5. `train.py` prints no training-set error, only the MLP loss.

## Causes of the differences

- **Wall times (`*.ms`)**: platform. This machine needs about 8 ms per FE step,
  against 3.5 ms in the pilot. Not expected to match.
- **Everything else**: the reproduced chains make different decisions, so all
  chain statistics differ. Candidates, in my order of likelihood:
  1. *Library version / platform → different KL basis* (conjectured, partly tested).
     `common.kl()` sorts `L = outer(w, w)`, which has exact ties (`L[i,j] == L[j,i]`),
     with numpy's non-stable `argsort`. The sorted entries 16 and 17 are tied, modes (5,0) and (0,5),
     so the cut at d = 16 keeps one of them depending on the sort implementation.
     The order of the 6 other tied pairs decides which mode each theta_k multiplies.
     Eigenvector signs from `eigh` are also implementation-dependent.
     Evidence for: posterior contrast `kap` and final bracket widths shift in the
     same direction in both cases, which points to a different problem, not
     chain noise. Evidence against: the two tie orders I tested (stable,
     reversed) give fe.acc 0.3406 and 0.3486, not 0.34395.
  2. *Library version / BLAS → rounding flip* (conjectured). A last-bit difference
     can flip one accept/reject decision near the threshold, and the chain then
     diverges. With IACT 400-1000 (ESS about 20-50), summaries can then differ by 10-30%.
  3. *Unset seed*: ruled out. All randomness used by these runs is seeded, and
     the runs are bitwise repeatable here.
  4. *Bug*: no evidence. But the pilot's results were saved by hand from stdout,
     so a mismatch between the saved code and the code that made the results
     cannot be excluded.

## Missing seeds and uncontrolled randomness in pilot/ (listed only, not fixed)

1. `common.py:8`, `kl()`: `np.argsort(-L.ravel())` is not stable, and `L` has exact ties.
   The order of the KL modes, and which of (5,0)/(0,5) is kept, depend on the numpy sort implementation.
2. `common.py:7`, `kl()`: `np.linalg.eigh` eigenvector signs are not fixed. They set the map theta -> field.
3. `train.py:8`: `eigh` of the POD matrix, signs not fixed. A sign flip changes the training targets and so the training path.
4. `train.py:12-15`: `random_state=0` is fixed, but scikit-learn recreates `RandomState(0)` at every
   `fit`, so all 5 stages reuse one shuffle order. The training path also depends on the scikit-learn version.
5. All scripts: no thread count is set, and nothing records the environment. Matrix products
   (MLP training, POD, `Pinv`) can change in the last bits with the thread count.
6. `mc.py:50-51`: `r0 = default_rng(3)` is drawn but multiplied by 0.0. The chain starts at the true theta (dead randomness).
7. `mc.py:8,49`, `mc2.py:11`, `mc3.py:3`, `data.py:2`, `mesh.py:4`: seeds 0, 1, 5, 7 are hard-coded.
   They are not in any config, not printed and not saved in the result JSON.
8. `mc2.py:11-16` (`DA`): it uses `default_rng(1)` but draws an extra uniform at each promotion, so its
   random stream is not shared with the FE chain. DA vs FE is not a common-random-numbers comparison.
9. `mesh.py:2`: writes `cm.py` into the working folder (a side effect, not randomness, but it changes the folder between runs).
10. Not a seed issue, but it limits reproducibility: an MH chain is chaotic under rounding (see cause 2).

## Case C (added later on 2026-12-18)

Run in a fresh copy, `scratch/pilot_run_caseC/bracket_mcmc_pilot/`, with the README arguments:
`SS=2 python data.py` (48 s, 0.17 GB), `SS=2 python train.py` (2 min 15 s, 1.7 GB),
`SS=2 python mc3.py 0.05 6000 0.05` (5 min 15 s, 0.07 GB). Result file:
`results/reproduction/caseC_2026-12-18.json`. The old values come from
`pilot/bracket_mcmc_pilot/results/caseC_all.json` (two JSON lines in one file).

- 18 of 96 keys match, 0 close, 78 DIFFERENT (4 of them wall times). Observed numerically.
- The checks hold again: `same = true` for P_w, P_c, PD_w and DAg; 0 stalls; 0 bound violations.
- The differences are much larger than in A and B: fe.acc 0.28 vs 0.25; posterior
  contrast `kap` median 193 vs 68; P_w.its 36.4 vs 21.1; DAg_its 11.6 vs 7.57.
- Surrogate for SS=2 (no old value saved): relative energy error median 0.539, 95% 2.64;
  relative observation error median 0.121, 95% 0.395; POD energy lost 7.5e-3.
  Prior contrast median 431, 95% 4895 (from `data.py`).

## Statistical comparison (observed numerically)

File: `results/reproduction/mcse_2026-12-18.json`. The per-step series came from
re-running the pilot's own functions (`mc.run`, `mc3.DAg`, `mc2.iact`) with
`scratch/tools/mcse_series.py`. Their averages equal the `mc3.py` output exactly in all three cases.
MCSE: batch means with 10 and 20 batches; for `iact_full` (a median, not a mean)
the rough Madras-Sokal approximation. "Within" = |new - old| <= 2 MCSE.

| case | key | new ± MCSE (10 b / 20 b) | old | \|d\|/MCSE | old within 2 MCSE? |
|---|---|---|---|---|---|
| A | fe.acc | 0.3538 ± 0.0027 / 0.0036 | 0.34395 | 3.6 / 2.8 | no |
| A | iact_full | 405 ± 137 (approx.) | 439 | 0.25 | yes |
| A | P_w.its | 6.031 ± 0.243 / 0.228 | 4.905 | 4.6 / 5.0 | no |
| A | DAg_its | 2.754 ± 0.075 / 0.081 | 2.510 | 3.3 / 3.0 | no |
| B | fe.acc | 0.2533 ± 0.0030 / 0.0033 | 0.2426 | 3.6 / 3.3 | no |
| B | iact_full | 507 ± 229 (approx.) | 782 | 1.2 | yes |
| B | P_w.its | 5.668 ± 0.053 / 0.046 | 4.880 | 14.9 / 17.2 | no |
| B | DAg_its | 2.107 ± 0.031 / 0.029 | 1.661 | 14.2 / 15.6 | no |
| C | fe.acc | 0.280 ± 0.0065 / 0.0067 | 0.250 | 4.6 / 4.5 | no |
| C | iact_full | 471 ± 354 (approx.) | 309 | 0.46 | yes |
| C | P_w.its | 36.41 ± 2.07 / 1.94 | 21.08 | 7.4 / 7.9 | no |
| C | DAg_its | 11.61 ± 0.73 / 0.57 | 7.57 | 5.6 / 7.1 | no |

Caveats: (1) the MCSE covers only the new chain; the old value has its own error,
so a two-sample test would use about sqrt(2) x MCSE (2.83 MCSE); A fe.acc with 20
batches (2.77) would then be inside, all other "no" stay "no". (2) Batch sizes
(300-2000) are not much larger than the IACT (400-1000), so the MCSE may be too small.
(3) The `iact_full` uncertainty is rough.

What this suggests (conjectured): a rounding flip alone would give a different chain
on the same posterior, so the differences should look like Monte Carlo noise. They are
3 to 17 MCSE, and in the same direction in all cases (more PCG iterations, higher
contrast). This favours cause 1 (a different KL basis, so a different truth, data and
posterior) over cause 2. It is still not confirmed.

## Proposed fixes for Phase 2 (not applied)

1. KL mode order: replace the non-stable `argsort` by an explicit, documented rule
   (sort by eigenvalue, then by a fixed tie-break such as (i + j, i)), and never cut
   inside a tie group. At d = 16 the cut splits (5,0)/(0,5): **decision for Akhilesh**:
   keep d = 16 with a fixed rule (anisotropic field), or use d = 15 or 17 (17 is inside the d = 16 to 64 scope).
2. Eigenvector signs: fix a sign convention after every `eigh` (KL in `common.kl`,
   POD in `train.py`), for example the entry of largest absolute value is positive.
3. Save the KL basis `M` (or its hash) with the data and the surrogate, and check it
   when loading, so a different basis is detected and not silently used.
4. Seeds: one root seed in the YAML config; independent streams from
   `numpy.random.SeedSequence.spawn` for truth, noise, proposals, DA uniforms and training;
   all seeds written to the result JSON.
5. Threads and environment: set thread variables in the run script and record
   `threadpoolctl` info, package versions and the git hash in every result JSON.
6. Results: written directly as JSON by the run script (no copying from stdout), plus the
   per-step series (decisions, PCG iterations), so MCSE needs no re-run.
7. Chains: random starts from the prior, burn-in, several chains with different seeds,
   R-hat and ESS (as in the pilot review).
8. Delayed acceptance: share the proposal and first-stage uniform streams with the FE
   chain (common random numbers), using a separate stream for the second-stage uniform.
9. Training: one seeded generator for all stages (no reset of `RandomState(0)` at every
   `fit`), or document the reset; remove the dead `r0 = default_rng(3)`.
10. Tests: basis hash is stable; two runs are bitwise identical; the decision-equality
    and bracket tests required by the project instructions.
