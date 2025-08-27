import os
import numpy as np
import pandas as pd
from sklearn import cluster
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.simplefilter("ignore", UserWarning)

import matplotlib.colors as mcolors

def color_gradient(c1, c2, mix_rate=0.0):
    c1 = np.array(mcolors.to_rgb(c1))
    c2 = np.array(mcolors.to_rgb(c2))
    return mcolors.to_hex((1-mix_rate)*c1 + mix_rate*c2)

color_gradient('red', 'blue', 0 * 3)

