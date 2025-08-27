from utilities import *
     
def birch(df, ax):
#     df = df.sample(frac=0.5)
    answer = len(df['color'].unique())
    labels = cluster.Birch(branching_factor=200, threshold=1, n_clusters=answer) \
                    .fit_predict(df[['x', 'y']])
    label_count = len(set(labels))
    plot_df(df, labels, ax=ax, s=5)
    info = f'cluster: {label_count}'
    ax.set_title(info)
    return len(df), None

benchmark('BIRCH', birch, figsize=(14, 16), wspace=0.2, hspace=0.3, top=0.9)