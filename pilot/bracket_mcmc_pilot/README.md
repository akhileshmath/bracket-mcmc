# Pilot: decision-exact MCMC with likelihood brackets

Needs Python 3, numpy, scipy, scikit-learn. CPU only.

    SS=1 python data.py && SS=1 python train.py      # 6000 solves, PCA-Net (SS=2: high contrast)
    SS=1 python mc3.py 0.05 20000 0.08               # case A: noise, steps, pCN step size
    SS=1 python mc3.py 0.01 20000 0.02               # case B
    SS=2 python mc3.py 0.05 6000 0.05                # case C
    SS=1 python mesh.py 128                          # mesh check

mc3.py prints two JSON lines: first the plain chains, then bracketed delayed acceptance.

Keys: P_w / P_c = brackets with surrogate / zero start; PD_w = adjoint variant;
DA = delayed acceptance with a direct solve; DAg_its = bracketed delayed acceptance;
its = mean PCG iterations per step; same = decisions identical to the finite element chain;
eps / te = bound / true observation error in noise units; del = delta;
warm_mean / cold_mean = iterations to reach eps <= 0.01.

Table entry "delayed acceptance, fixed tolerance" = promoted x warm_mean (an estimate).
Surrogate error figures come from train.py's printed output.
Bounds assume exact arithmetic. The reference is the discrete model, not the PDE.
Not reviewed: reproduce before using any number.
