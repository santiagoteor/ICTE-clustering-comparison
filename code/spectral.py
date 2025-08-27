from utilities import *

def spectral(df, ax):
#     if len(df) > 3000:
#         df = df.sample(frac=0.5)
    answer = len(df['color'].unique())
    labels = cluster.SpectralClustering(n_clusters=answer, affinity='nearest_neighbors', n_init=10).fit_predict(df[['x', 'y']])
    label_count = len(set(labels))
    plot_df(df, labels, ax=ax, s=5)
    info = f'cluster: {label_count}\n' + \
           f'answer: {answer}'
    ax.set_title(info)
    return len(df), None

benchmark('Spectral Clustering (discretize)', spectral, figsize=(14, 16), wspace=0.2, hspace=0.3, top=0.9)
