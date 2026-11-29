import numpy as np

def psi(tr, lt, bins=10):
    edges = np.percentile(tr, np.linspace(0, 100, bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    p_tr = np.histogram(tr, bins=edges)[0] / len(tr) + 1e-6
    p_lt = np.histogram(lt, bins=edges)[0] / len(lt) + 1e-6
    return np.sum((p_lt - p_tr) * np.log(p_lt / p_tr))