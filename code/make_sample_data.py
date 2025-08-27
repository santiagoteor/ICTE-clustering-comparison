import numpy as np, pandas as pd
from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=300, centers=4, n_features=4, random_state=42, cluster_std=1.6)
df = pd.DataFrame(X, columns=["f1","f2","f3","f4"])
df.to_csv("data/sample.csv", index=False)
print("Wrote data/sample.csv")