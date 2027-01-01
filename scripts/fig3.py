import sys
sys.path.append("src")
import matplotlib.pyplot as plt
import numpy as np
from train import train
from model import forward
from analysis import count_spokes

cases = [
    ("odd_big",    [[-2.0], [2.0]], [1.0, -1.0]),
    ("odd_small",  [[-1/3], [1/3]], [1.0, -1.0]),
    ("even_big",   [[-2.0], [2.0]], [1.0,  1.0]),
    ("even_small", [[-1/3], [1/3]], [1.0,  1.0]),
]

xs = np.linspace(-3, 3, 500).reshape(-1, 1)          
fig, axes = plt.subplots(1, 4, figsize=(18, 4))      

for ax, (name, X, Y) in zip(axes, cases):           
    X = np.array(X)
    Y = np.array(Y)
    theta, snaps = train(X, Y, N=1000, step=1.0, lam=0.01, beta=np.inf, init_scale=1e-4,
                         steps=1_000_000, seed=0, save_every=20_000, print_every=250_000)
    np.savez(f"results/fig3_{name}.npz", theta=theta, snaps=snaps, X=X, Y=Y)

    k, angle, kept, centers = count_spokes(theta, tol=1e-8, eps=np.pi * 1e-3)
    bends = []
    for w, b in centers:
        if w == 0:
            continue
        if abs(b / w) <= 3:
            bends.append(-b / w)
    print(name, "bends at", sorted(bends))

    predictions = forward(xs, theta)[0]
    ax.plot(xs[:, 0], predictions)
    ax.scatter(X[:, 0], Y)
    for bend in bends:
        ax.axvline(bend, linestyle="--")
    ax.set_title(name)

fig.tight_layout()                                   
fig.savefig("figures/fig3.png", dpi=150)

