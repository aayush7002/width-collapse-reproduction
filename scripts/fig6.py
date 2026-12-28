import sys
sys.path.append("src")
import matplotlib.pyplot as plt
import numpy as np
from train import train
from model import forward
from analysis import count_spokes

X = np.array([[0,0], [-2,1], [0,2], [2,1], [1,-1]])
Y = np.array([1, 0, 1, 1, -1])

betas = [10, 100, 1000, np.inf]

g = np.linspace(-3, 3, 150)
G1, G2 = np.meshgrid(g, g)
grid = np.column_stack([G1.ravel(), G2.ravel()])
fig = plt.figure(figsize=(20, 5))

for i, beta in enumerate(betas):
    theta, snaps = train(X, Y, N=1000, step=1.0, lam=0.01, beta=beta, init_scale=1e-4,
                         steps=1_000_000, seed=0, save_every=20_000, print_every=250_000)
    np.savez(f"results/fig6_beta{beta}.npz", theta=theta, snaps=snaps, X=X, Y=Y)
    k, angle, kept, centers = count_spokes(theta, tol=1e-8, eps=np.pi * 1e-3)
    F = forward(grid, theta)[0].reshape(G1.shape)
    dF_dx2, dF_dx1 = np.gradient(F, g, g)
    slope = np.sqrt(dF_dx1**2+dF_dx2**2)
    steepest = slope.max()
    print(f"noise={1/beta:g}: {k} groups, kept {kept}, steepest slope = {steepest:.2f}")
    ax = fig.add_subplot(1, 4, i + 1, projection="3d")
    ax.plot_surface(G1, G2, F, cmap="Spectral", alpha=0.85, linewidth=0)
    ax.scatter(X[:, 0], X[:, 1], Y, color="blue", s=30)
    ax.set_title(f"noise = {1/beta:g}")

fig.tight_layout()
fig.savefig("figures/fig6.png", dpi=150, bbox_inches="tight")