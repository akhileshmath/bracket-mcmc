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
