# config.py
"""Default hyperparameters for RepuLink (paper Sec. The RepuLink Model)."""

# Numerical stability constant (paper c).
EPSILON = 1e-6

# Beta(tau, tau) prior strength for adaptive mixing (paper Sec. Reputation Function).
# tau = 1 is the canonical uniform Beta(1, 1) used throughout the paper.
TAU_PRIOR = 1.0

# Backward propagation (BEPP / BERP).
# BETA / LAMBDA control the saturation rate of g(N) and r(P).
# GAMMA_PEN / GAMMA_REW are the per-mechanism multi-hop discounts. Decoupling
# these (vs the older single GAMMA) lets penalty and reward propagation be
# tuned independently — empirically, BEPP and BERP target different metrics
# (malicious-action rate vs honest-endorsement rate respectively) and want
# different optimal hop discounts. Both must lie in (0, 1) for the Neumann
# series to converge (paper Theorem thm:backward-convergence).
BETA = 0.1
LAMBDA = 0.3
GAMMA_PEN = 0.5
GAMMA_REW = 0.5
# Backward-compat alias: many existing call sites still pass `gamma=...` to
# EndorsementPenalty / EndorsementReward. We keep GAMMA pointing at a
# common default so those call sites compile without changes; new code
# should use GAMMA_PEN / GAMMA_REW explicitly.
GAMMA = GAMMA_PEN

# Iterative routines.
MAX_ITER = 1000
CONVERGENCE_THRESHOLD = 1e-5
