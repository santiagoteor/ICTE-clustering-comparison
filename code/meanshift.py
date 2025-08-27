from utilities import *

def meanshift(df, ax):
#     df = df.sample(frac=0.5)
    answer = len(df['color'].unique())
    bandwidth = []
    for c in df.color.unique():
        ebw = cluster.estimate_bandwidth(df.loc[df.color == c, ['x', 'y']])
        bandwidth.append(ebw)
    bw = np.array(bandwidth).mean()
    labels = cluster.MeanShift(bandwidth=bw).fit_predict(df[['x', 'y']])
    label_count = len(set(labels))
    plot_df(df, labels, ax=ax, s=5)
    info = f'cluster: {label_count}\n' + \
           'bandwidth={:.1f}'.format(bw)
    ax.set_title(info)
    return len(df), None

benchmark('Mean Shift', meanshift, figsize=(14, 16), wspace=0.2, hspace=0.5, top=0.9)