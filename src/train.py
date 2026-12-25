import time
import numpy as np
from model import forward, loss


def train(X, Y, N=1000, step=1.0, lam=0.01, beta=np.inf, init_scale=1e-4,
          steps=2_000_000, seed=0, save_every=20_000, print_every=10_000):
    rng = np.random.default_rng(seed)
    M, d = X.shape
    s = step / N
    theta = rng.normal(size=(N, d + 2)) * init_scale
    snapshots = [theta.copy()]

    print(0,loss(X,Y,theta,lam))
    for k in range(1, steps + 1):
        rand = rng.integers(M)
        x = X[rand:rand+1]
        pred, z = forward(x,theta)
        y=Y[rand]
        error = pred[0] - y
        z=z[0]
        on = (z>0)
        a=theta[:,0]
        coef_w = 2*error*a*on
        grad_a = 2*error*np.maximum(0,z)
        grad_w = coef_w[:, None]*x[0]
        grad_b=coef_w
        grad = np.column_stack([grad_a, grad_w, grad_b])
        theta = theta - s*grad - 2*s*lam*theta
        if np.isfinite(beta):
            theta = theta + np.sqrt(2 * s / beta) * rng.normal(size=theta.shape)
        if k%save_every == 0:
            snapshots.append(theta.copy())
        if k%print_every==0:
            print(k)
            print(loss(X,Y,theta,lam))
        pass

    return theta, np.array(snapshots)

if __name__ == "__main__":
    X = np.array([[0., 0.], [1., 0.], [2., 0.],
                  [0., 1.], [1., 1.], [2., 1.],
                  [0., 2.], [1., 2.], [2., 2.]])        # the 3x3 grid
    Y = np.array([1., 0., 1., 0., 0., 0., 0., 1., 1.])  # answers from the authors' notebook
    t = time.time()
    theta, snaps = train(X, Y, N=100, steps=20_000, print_every=2_000)
    print("seconds:", time.time() - t)