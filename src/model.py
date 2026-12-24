import numpy as np

def forward(X, theta):
    a = theta[:,0]
    W=theta[:,1:-1]
    b=theta[:,-1]
    z= X @ W.T + b
    relu_z = np.maximum(0,z)
    predictions = np.mean(a*relu_z, axis =1)
    return predictions, z

def loss(X, Y, theta, lam):
    pred, _ = forward(X, theta)
    N = theta.shape[0]
    mistake = pred -Y
    avg = np.mean(mistake**2)
    tax = np.sum(theta**2)* lam/N
    return avg+tax

if __name__ == "__main__":
    theta = np.array([[2., 1., 0.], [1., -1., 1.]])
    X = np.array([[-1.], [0.], [2.]])
    Y = np.array([1., 0., 2.])
    pred, z = forward(X, theta)
    print(pred)
    print(loss(X, Y, theta, 0.1))
