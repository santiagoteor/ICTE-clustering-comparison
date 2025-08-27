import importlib
import numpy as np
from time import perf_counter

# scikit-learn fallbacks
from sklearn.cluster import KMeans, AgglomerativeClustering, Birch, DBSCAN, MeanShift, OPTICS, SpectralClustering
from sklearn.mixture import GaussianMixture

DEFAULTS = {
    "kmeans": {"n_clusters": 5, "n_init": 10},
    "agglomerative": {"n_clusters": 5, "linkage": "ward"},
    "birch": {"n_clusters": 5},
    "dbscan": {"eps": 0.5, "min_samples": 5},
    "meanshift": {"bin_seeding": True},
    "optics": {"min_samples": 5},
    "spectral": {"n_clusters": 5, "assign_labels": "kmeans"},
    "gaussian_mixture": {"n_components": 5},
}

def try_user_impl(name):
    """Attempt to import user's module (e.g., code.kmean) and discover a callable.
    Expected callables (first found wins):
        - run(X, **params) -> labels
        - fit_predict(X, **params) -> labels
        - Class with fit_predict method
    """
    module_map = {
        "kmeans": "kmean",
        "agglomerative": "agglomerative",
        "birch": "birch",
        "dbscan": "dbscan",
        "meanshift": "meanshift",
        "optics": "optics",
        "spectral": "spectral",
        "gaussian_mixture": "gaumix",
    }
    mod_name = module_map.get(name, name)
    try:
        m = importlib.import_module(f"code.{mod_name}")
    except Exception:
        return None

    for cand in ("run", "fit_predict"):
        fn = getattr(m, cand, None)
        if callable(fn):
            def _runner(X, **params):
                return fn(X, **params)
            return _runner

    for attr in dir(m):
        obj = getattr(m, attr)
        if hasattr(obj, "fit_predict"):
            def _runner(X, **params):
                inst = obj(**params) if callable(obj) else obj
                return inst.fit_predict(X)
            return _runner
    return None

def sklearn_runner(name, params):
    if name == "kmeans":
        model = KMeans(**params)
    elif name == "agglomerative":
        model = AgglomerativeClustering(**params)
    elif name == "birch":
        model = Birch(**params)
    elif name == "dbscan":
        model = DBSCAN(**params)
    elif name == "meanshift":
        model = MeanShift(**params)
    elif name == "optics":
        model = OPTICS(**params)
    elif name == "spectral":
        model = SpectralClustering(**params)
    elif name == "gaussian_mixture":
        model = GaussianMixture(**params)
    else:
        raise ValueError(f"Unknown algorithm: {name}")

    def _runner(X, **_):
        if hasattr(model, "fit_predict"):
            return model.fit_predict(X)
        else:
            labels = model.fit(X).predict(X)  # GMM path
            return labels
    return _runner

def run_algorithm(name, X, params=None):
    params = dict(DEFAULTS.get(name, {}), **(params or {}))
    runner = try_user_impl(name)
    if runner is None:
        runner = sklearn_runner(name, params)

    t0 = perf_counter()
    labels = runner(X, **params)
    dt = perf_counter() - t0

    labels = np.asarray(labels)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    return labels, dt, n_clusters