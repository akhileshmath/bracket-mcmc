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
