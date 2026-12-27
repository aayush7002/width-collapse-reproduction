import sys
sys.path.append("src")
import numpy as np
from train import train

X = np.array([[0., 0.], [1., 0.], [2., 0.],
              [0., 1.], [1., 1.], [2., 1.],
              [0., 2.], [1., 2.], [2., 2.]])
Y = np.array([1., 0., 1., 0., 0., 0., 0., 1., 1.])

for init in [1e-4, 1e-3]:
    theta, snaps = train(X, Y, N=1000, step=1.0, lam=0.01,
                         init_scale=init, steps=2_000_000, seed=0)
    np.savez(f"results/fig1_init{init:g}.npz",
             theta=theta, snaps=snaps, X=X, Y=Y)