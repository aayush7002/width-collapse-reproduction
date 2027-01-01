import numpy as np
from sklearn.cluster import DBSCAN

def count_spokes(theta, tol=1e-8, eps=np.pi * 1e-3):
    V = theta[:, 1:]                 
    norms = np.linalg.norm(V, axis = 1)
    mask = norms > tol
    V = V[mask]
    norms = norms[mask]
    U = V / norms[:, None]      
    D = np.arccos(np.clip(U @ U.T, -1, 1))  
    labels = DBSCAN(eps=eps, min_samples=1, metric="precomputed").fit_predict(D)
    groups = np.unique(labels)
    max_angle = 0.0
    centers = []                                   # add before the loop
    for g in groups:
        pts = U[labels == g]
        angles = np.arccos(np.clip(pts @ pts.T, -1, 1))
        max_angle = max(max_angle, angles.max())
        c = pts.mean(axis=0)                       
        centers.append(c / np.linalg.norm(c))      
    return len(groups), float(max_angle), len(U), np.array(centers)  

def fingerprints(centers, X, edge_tol=1e-3):
    vals = X @ centers[:, :-1].T + centers[:, -1]  
    pats = np.sign(vals)                           
    pats[np.abs(vals) < edge_tol] = 0              
    return pats.T.astype(int)                       
    
if __name__ == "__main__":
    for name in ["fig1_init0.0001", "fig1_init0.001"]:
        theta = np.load(f"results/{name}.npz")["theta"]
        print(name, count_spokes(theta))