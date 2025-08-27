from utilities import *
   
def kmeans(df, ax):
#     df = df.sample(frac=0.5)
    answer = len(df['color'].unique())
    labels = cluster.KMeans(n_clusters=answer).fit_predict(df[['x', 'y']])
    label_count = len(set(labels))
    plot_df(df, labels, ax=ax, s=5)
    info = f'cluster: {label_count}'
    ax.set_title(info)
    return len(df), None

benchmark('K Means', kmeans, figsize=(14, 16), wspace=0.2, hspace=0.4, top=0.9)

