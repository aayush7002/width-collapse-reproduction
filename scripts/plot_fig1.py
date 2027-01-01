import sys
sys.path.append("src")
import numpy as np
import matplotlib.pyplot as plt
from model import forward
from analysis import count_spokes

data = np.load("results/fig1_init0.001.npz")
theta, snaps, X, Y = data["theta"], data["snaps"], data["X"], data["Y"]
k, max_angle, kept, centers = count_spokes(theta)

fig = plt.figure(figsize=(16, 5))

ax1 = fig.add_subplot(1, 3, 1, projection="3d")
g = np.linspace(-1, 3, 200)
G1, G2 = np.meshgrid(g, g)
grid = np.column_stack([G1.ravel(), G2.ravel()])
F = forward(grid, theta)[0].reshape(G1.shape)
ax1.plot_surface(G1, G2, F, cmap="Spectral", alpha=0.8, linewidth=0)
ax1.scatter(X[:, 0], X[:, 1], Y, color="blue", s=30, depthshade=False)
ax1.set_title("Learned function")

ax2 = fig.add_subplot(1, 3, 2, projection="3d")
for i in range(0, theta.shape[0], 5):                 
    path = snaps[:, i, 1:]
    ax2.plot(path[:, 0], path[:, 1], path[:, 2], color="tab:blue", alpha=0.3, lw=0.8)
ax2.scatter(theta[:, 1], theta[:, 2], theta[:, 3], color="tab:red", s=4)
ax2.set_xlabel("w1"); ax2.set_ylabel("w2"); ax2.set_zlabel("b")
ax2.set_title(f"Input weights and biases ({k} spokes)")

ax3 = fig.add_subplot(1, 3, 3)
xs = np.linspace(-0.5, 2.5, 400)
for w1, w2, b in centers:
    if abs(w2) > 1e-6:
        ax3.plot(xs, -(w1 * xs + b) / w2, color="tab:orange")
    else:
        ax3.axvline(-b / w1, color="tab:orange")      # vertical line
ax3.scatter(X[:, 0], X[:, 1], color="tab:blue", zorder=3)
ax3.set_xlim(-0.5, 2.5); ax3.set_ylim(-0.5, 2.5)
ax3.set_title("Kink hyperplanes")

fig.tight_layout()
fig.savefig("figures/fig1.png", dpi=150)