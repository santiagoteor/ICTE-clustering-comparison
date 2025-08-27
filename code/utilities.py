import os
import numpy as np
import pandas as pd
from sklearn import cluster
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import mixture
import math
from datetime import datetime
import warnings
warnings.simplefilter("ignore", UserWarning)
import matplotlib as mpl

def color_gradient(c1, c2, mix_rate=0.0):
    c1 = np.array(mpl.colors.to_rgb(c1))
    c2 = np.array(mpl.colors.to_rgb(c2))
    return mpl.colors.to_hex((1-mix_rate)*c1 + mix_rate*c2)

def create_n_colors(n):
    a = []
    for i in range(n):
        r = i / n
        c = ''
        if r < 1 / 3:
            c = color_gradient('red', 'blue', r * 3)
        elif r < 2 / 3:
            c = color_gradient('blue', 'green', (r - 1/3) * 3)
        else:
            c = color_gradient('green', 'red',  (r - 2/3) * 3)
        a.append(c)
    return a

def plot_df(df, colors, **kwargs):
    cmap = create_n_colors(len(set(colors)))
    c = list(map(lambda x: cmap[x], colors))
    return sns.scatterplot(data=df, x='x', y='y', c=c, **kwargs)

def sec(start_time, end_time):
    diff = end_time - start_time
    s, ms = diff.seconds, diff.microseconds
    return f'{s}.{str(ms)[:2]}'

def benchmark(suptitle, callback, figsize=(5, 5), **kwargs):
    csv_files = []
    for dirname, _, filenames in os.walk('E:/GENIAL/UK/ICT/Project/data'):
        for filename in sorted(filenames):
            csv_files.append(os.path.join(dirname, filename))
            
    COLS = 6
    ROWS = math.ceil(len(csv_files) / COLS)
    ROWS += int(ROWS == 1)
    fig, axes = plt.subplots(ROWS, COLS, figsize=figsize)
    plt.suptitle(suptitle, fontsize=20)
    plt.tight_layout()
    plt.subplots_adjust(**kwargs)
    mean_times = []
    current_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")  # Current date and time formatted
    for i, csv in enumerate(csv_files):
        r, c = i // COLS, i % COLS
        ts = datetime.now()
        items, tm = callback(pd.read_csv(csv), ax=axes[r][c])
        if type(tm) == type(None):
            tm = sec(ts, datetime.now())
        else:
            tm = sec(tm[0], tm[1])
        title = axes[r][c].get_title()
        axes[r][c].set_title(title+'\n'+f'{items} items ({tm}sec)')
        if float(tm) != 0:
            mean_times.append(items / float(tm))
        else :
            mean_times.append(items / 1)
    print(suptitle, 'process average {:.2f} item(s)/sec'.format(np.mean(mean_times)))
    for ax in axes.flatten():
        ax.axis('off')
    output_path = os.path.join("E:/GENIAL/UK/ICT/Project/output", f"{suptitle}_{current_datetime}.png")
    fig.savefig(output_path)
      
 
    