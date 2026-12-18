# bracket-mcmc

Code for the paper (working title) "Decision-exact MCMC for PDE inverse problems
with neural-operator starting guesses and computable likelihood brackets" by
Akhilesh Yadav. A Metropolis-Hastings step only needs to know the sign of
log u - (Phi(theta) - Phi(theta')). A surrogate gives a starting guess, an
a posteriori bound gives an interval for the misfit Phi, and preconditioned CG
tightens the interval only until the accept/reject decision is certain, so the
chain is decision-exact relative to the finite element model. The test problem
is 2D linear elliptic diffusion with a log-normal coefficient and noisy local
averages as data. The folder `pilot/` holds the original pilot code and results;
the pilot is unreviewed and its numbers should not be cited (see
`notes/pilot_review.md`). The package lives in `src/bracket_mcmc/`.

## Usage

    python -m venv .venv && .venv/bin/pip install -e ".[dev]"   # or: uv venv && uv pip install -e ".[dev]"
    sh scripts/install_hooks.sh
    python scripts/make_data.py configs/default_caseA.yaml        # data/ (KL hash saved)
    python scripts/train_surrogate.py configs/default_caseA.yaml  # weights/ (KL hash checked)
    python scripts/run_experiment.py configs/default_caseA.yaml   # results/experiments/
    pytest              # fast tests (< 2 min)
    pytest -m slow      # full reproduction of the Phase 1 pilot numbers (about 25 min)

`configs/default_case*.yaml` use d = 17 (see `notes/decisions.md`);
`configs/pilot_case*.yaml` reproduce the frozen pilot (d = 16, pilot order) and are
for reproduction only. Every result JSON records the config, seeds, git commit,
package versions, thread settings and wall time.
