# Energy-Aware Clustering — Comparative Study (8 Algorithms)

## 📌 Overview
This repository contains a **comparative study of 8 clustering algorithms** with a focus on **energy/power consumption** implications.  
It includes Python implementations and an exploratory Jupyter notebook used to run experiments and visualize results.

Algorithms included:
- K-Means (`kmean.py`)
- Agglomerative (`agglomerative.py`)
- BIRCH (`birch.py`)
- DBSCAN (`dbscan.py`)
- Mean Shift (`meanshift.py`)
- OPTICS (`optics.py`)
- Spectral Clustering (`spectral.py`)
- Gaussian Mixture (`gaumix.py`)

A baseline and utilities are provided in:
- `sklearn_clustering_methods_baseline.py`
- `utilities.py`

> Presentation deck: see **docs/EnergyAwareClustering_Presentation.pptx**.

---

## 📂 Repository Structure
```
ICTE-clustering-comparison/
│── code/
│   ├── agglomerative.py
│   ├── birch.py
│   ├── dbscan.py
│   ├── gaumix.py
│   ├── kmean.py
│   ├── meanshift.py
│   ├── optics.py
│   ├── spectral.py
│   ├── sklearn_clustering_methods_baseline.py
│   ├── utilities.py
│   ├── run_all.py                 
│   ├── algorithms_adapters.py     
│   ├── metrics.py                 
│   └── Project notebook.ipynb
│── docs/
│   └── EnergyAwareClustering_Presentation.pptx  # optional
│── README.md
│── requirements.txt
│── .gitignore
```

---

## ⚙️ Environment & Setup
```bash
# Clone
git clone https://github.com/santiagoteor/ICTE-clustering-comparison.git
cd ICTE-clustering-comparison

# (Optional) Create a virtual env
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🧪 How to Run

### Option A — Notebook
```bash
jupyter notebook "code/Project notebook.ipynb"
```

### Option B — Unified runner (scripts)
1) (Optional) Generate a tiny sample dataset
```bash
python code/make_sample_data.py   # writes data/sample.csv
```

2) Run all algorithms with defaults
```bash
python code/run_all.py --data data/sample.csv --standardize --out outputs/results.csv
```

3) Select algorithms or override parameters
```bash
python code/run_all.py --data data/sample.csv --algos kmeans dbscan optics --standardize   --params kmeans.n_clusters=4 dbscan.eps=0.3 dbscan.min_samples=10
```

The runner first tries your own implementations (`code/kmean.py`, `code/dbscan.py`, etc.). If a user implementation is missing or incompatible, it **falls back to scikit-learn** so the pipeline remains reproducible.

---

## 📈 Results (example table)
Once you run the pipeline, a CSV is saved to `outputs/results.csv`. You can paste a small snippet like:

| algorithm | n_clusters | runtime_s | silhouette | davies_bouldin | calinski_harabasz |
|-----------|------------|-----------|------------|-----------------|-------------------|
| kmeans    | 4          | 0.0152    | 0.6213     | 0.8157          | 1801.23           |
| dbscan    | 3          | 0.0047    | 0.5871     | 0.9102          | 1550.48           |

> Tip: store complete CSVs in `outputs/` (gitignored), and paste only a small readable table here.

---

## 🔒 Data & Reproducibility
- Fix random seeds where applicable for reproducible clustering runs.
- Document hardware/OS briefly if you compare runtimes.

---

## 🧾 Attribution
This project originated as part of the ICTE coursework and has been **cleaned and organized for public demonstration**.