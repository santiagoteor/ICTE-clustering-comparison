
from utilities import *

def dbscan(df, ax):
#     df = df.sample(frac=0.5)
    answer = len(df['color'].unique())
    l, r = [1e-6, 1e2]
    while r - l > 1e-6:
        eps = (l + r) / 2
        start = datetime.now()
        labels = cluster.DBSCAN(eps=eps, min_samples=2, leaf_size=30).fit_predict(df[['x', 'y']])
        end = datetime.now()
        label_count = len(set(labels))
        if label_count < answer:
            r = eps - 1e-6
        else:
            l = eps + 1e-6
    plot_df(df, labels, ax=ax, s=5)
    info = f'cluster: {label_count}\n' + \
           'eps: {:.1f}'.format(eps)
    ax.set_title(info)
    return len(df), (start, end)
    

benchmark('DBSCAN', dbscan, figsize=(14, 16), wspace=0.2, hspace=0.5, top=0.9)