import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def compute_metrics(X, labels):
    result = {
        "silhouette": None,
        "davies_bouldin": None,
        "calinski_harabasz": None,
    }
    unique = np.unique(labels)
    if len(unique) <= 1:
        return result
    try:
        result["silhouette"] = float(silhouette_score(X, labels))
    except Exception:
        pass
    try:
        result["davies_bouldin"] = float(davies_bouldin_score(X, labels))
    except Exception:
        pass
    try:
        result["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
    except Exception:
        pass
    return result