# Decisions

**2026-12-18: KL truncation d = 17.** Decision: d = 17 is the default for all new
runs; the KL modes are ordered by eigenvalue (descending), then by (i, j) in
lexicographic order. Reason: d = 16, used by the pilot, splits the tied pair
(0,5), (5,0), whose eigenvalues are exactly equal, so which mode is kept depends
on the sort implementation (this made the pilot irreproducible across platforms).
d = 17 is the smallest d >= 16 that falls between distinct eigenvalues; it keeps
both modes, so the prior is symmetric in x and y again. Variance captured: 0.7099
(0.6991 at d = 16). Source: `results/kl/eigenvalues_n64_l0.3.json`. Pilot
reproduction tests keep d = 16 and the pilot order.
