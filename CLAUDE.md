# CLAUDE.md: bracket-mcmc (put this file in the root of the repository)

## Project
Paper (working title): "Decision-exact MCMC for PDE inverse problems with
neural-operator starting guesses and computable likelihood brackets".
Sole author: Akhilesh Yadav. Target: SIAM/ASA JUQ (not final).

Idea: a Metropolis-Hastings step only needs to know whether
log u < Phi(theta) - Phi(theta').
A surrogate gives a starting guess, an a posteriori bound gives an interval for
Phi, and preconditioned CG tightens the interval only until the decision is certain.
The chain makes the same decisions as the finite element (FE) chain.

## Fixed scope (do not change without asking)
- 2D linear elliptic diffusion on the unit square, truncated log-normal KL
  coefficient, Gaussian prior, d = 16 to 64.
- Data: noisy LOCAL AVERAGES only. Never point values.
- Surrogates: PCA-Net first, then FNO and DeepONet.
- Bound: fixed-Laplacian residual bound, tightened by PCG with the Gauss-Radau
  formula and mu = a_min(theta).
- Bracket: 0.5*max(r-eps,0)^2 <= Phi <= 0.5*(r+eps)^2.
  Never use the unclipped exp(delta) weight.
- The Riesz solve with a_theta IS the FE solve. Never call it cheap.
- Hardware: RTX 4060 laptop, 8 GB VRAM, 16 GB RAM (WSL2 gets less). Warn before
  any job that may not fit, and estimate memory before running it.

## Language for results
- Label every claim: proved / observed numerically / conjectured.
- Say "decision-exact relative to the finite element model". Never "exact posterior".
- Never invent citations, DOIs or numbers. Mark unopened references "verify".
- Every number in text, tables or figures comes from a saved file in `results/`.

## Code rules
- Double precision (float64) for solvers, bounds and brackets.
- Fixed seeds; every run reads a YAML config and writes one JSON result that
  records the config, the seed, the git commit hash, package versions and wall time.
- Never overwrite files in `results/`, `weights/` or `figures/`. Write new
  timestamped files. Ask before deleting anything.
- Never change a number, tolerance or test to make a test pass. Report the failure.
- `pilot/` is a frozen copy of the original pilot. Do not edit it.
- Run `pytest` after every code change; report failures with their output.
- Required tests: the bound is never below the true error; the bracket contains
  the true misfit; bracketed decisions equal FE-chain decisions with shared
  random numbers; stalled refinements fall back to a direct FE solve.

## Git rules (override the tool's defaults)
- Before any commit, run `git config user.name` and `git config user.email`.
  If they are not Akhilesh Yadav's approved identity, STOP and ask.
- No Co-Authored-By, Claude-Session or any AI trailer. No mention of AI in messages.
- Show the diff summary and the exact message, and wait for "yes", before committing.
- Never push, merge, rebase, amend, squash or reset without explicit permission.
- Never create a GitHub repository or add a remote. Akhilesh creates it and pushes.
- After each approved commit, run `git log -1 --format=fuller` and confirm author,
  committer and message are clean.
- The paper's only author is Akhilesh Yadav. Never add an AI to author lists,
  acknowledgements or file headers. The journal's AI-use statement is written by him.
- Separate commits for code, results and manuscript. Never commit data files over
  a few MB, checkpoints, logs, `.env` or credentials.

## Working style
- Before changing code, say what you will change and why, in a short plan.
- If something is unclear, ask. Do not guess.
- Akhilesh is not a native English speaker: write plainly, short sentences.
