from utilities import *

def optics(df, ax):
#     df = df.sample(frac=0.5)
    answer = len(df['color'].unique())
    clust = cluster.OPTICS(min_samples=20, xi=0.05, metric='euclidean') \
                   .fit(df[['x', 'y']])
    reachability = clust.reachability_[clust.ordering_]
    labels = clust.labels_[clust.ordering_]
    label_count = len(set(labels))
    df['label'] = labels
    df_found = df.loc[df[df.label != -1].index, ['x', 'y', 'label']]
    plot_df(df_found, df_found['label'], ax=ax, s=5)
    df_notfound = df.loc[df[df.label == -1].index, ['x', 'y', 'label']]
    ax.plot(df_notfound['x'], df_notfound['y'], 'k+', alpha=0.1, markersize=3)
    info = f'cluster: {label_count}'
    ax.set_title(info)
    return len(df), None

benchmark('OPTICS', optics, figsize=(14, 16), wspace=0.2, hspace=0.5, top=0.9)