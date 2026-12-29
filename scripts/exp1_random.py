import sys
sys.path.append("src")
import numpy as np
from math import comb
from train import train
from analysis import count_spokes, fingerprints

for M in [5, 9, 15]:
    for seed in [0, 1, 2]:
        rng = np.random.default_rng(100 + seed)
        X = rng.uniform(-2, 2, size=(M, 2))
        Y = rng.uniform(-1, 1, size=M)

        theta, snaps = train(X, Y, N=1000, step=1.0, lam=0.01, beta=np.inf, init_scale=1e-4,
                             steps=1_000_000, seed=0, save_every=20_000, print_every=250_000)
        np.savez(f"results/exp1_M{M}_s{seed}.npz", theta=theta, snaps=snaps, X=X, Y=Y)

        k, angle, kept, centers = count_spokes(theta, tol=1e-8, eps=np.pi * 1e-3)
        P = 0
        for i in range(3):
            P += comb(M - 1, i)
        pats = fingerprints(centers, X)
        unique = len({tuple(p) for p in pats})
        print(f"M={M} seed={seed}: spokes={k}, ceiling={2*P-1}, unique fingerprints={unique}")