import sys
sys.path.append("src")
import numpy as np
from analysis import count_spokes, fingerprints

for M in [5, 9, 15]:
    for seed in [0, 1, 2]:
        data = np.load(f"results/exp1_M{M}_s{seed}.npz")
        theta = data["theta"]
        X = data["X"]

        k, angle, kept, centers = count_spokes(theta, tol=1e-8, eps=np.pi * 1e-3)
        onpoint = 0
        for c in centers:
            dist = np.abs(X @ c[:2] + c[2]) / np.linalg.norm(c[:2])
            if dist.min() < 0.01:
                onpoint+=1
        print(f"M={M} seed={seed}: {onpoint} of {k} creases pass through a point")