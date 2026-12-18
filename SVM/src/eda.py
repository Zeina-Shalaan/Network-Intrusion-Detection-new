"""Exploratory Data Analysis — Person 3 (SVM, Mennatallah Fouad).

Converted from notebooks/eda.ipynb. Reads raw CSVs from the central data/raw/ folder.
"""

import matplotlib
matplotlib.use("Agg")


def display(obj):
    """Fallback replacement for Jupyter display() when run as a script."""
    print(obj)


# --- Section (cell 0) ---
# # UNSW-NB15 Exploratory Data Analysis — Person 3 SVM
# This notebook explores the supplied **training CSV only**. Do not use the official test set for tuning or model selection.


# %% Cell 1
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
DATA = Path(__file__).resolve().parents[2] / 'data' / 'raw' / 'UNSW_NB15_training-set.csv'
df = pd.read_csv(DATA, low_memory=False)
print('Shape:', df.shape)
display(df.head())


# %% Cell 2
display(pd.DataFrame({'dtype': df.dtypes.astype(str), 'missing': df.isna().sum(), 'unique': df.nunique()}))
print('Duplicate rows:', df.duplicated().sum())
print('Target counts:')
display(df['label'].value_counts().rename(index={0:'Normal (0)',1:'Attack (1)'}))
display(df['label'].value_counts(normalize=True).rename(index={0:'Normal (0)',1:'Attack (1)'}))


# %% Cell 3
ax = df['label'].value_counts().sort_index().plot(kind='bar', rot=0, title='Binary label distribution — training file')
ax.set_xticklabels(['Normal (0)', 'Attack (1)']); ax.set_ylabel('Records'); plt.tight_layout(); plt.close()


# %% Cell 4
if 'attack_cat' in df.columns:
    cats = df.loc[df['label'] == 1, 'attack_cat'].fillna('Unknown').astype(str).str.strip().value_counts()
    display(cats.rename_axis('Attack category').to_frame('Records'))
    cats.sort_values().plot(kind='barh', title='Attack categories — training file')
    plt.xlabel('Records'); plt.tight_layout(); plt.close()


# %% Cell 5
numeric = df.drop(columns=[c for c in ['id','label','attack_cat'] if c in df.columns]).select_dtypes(include='number')
display(numeric.describe().T)
display(df.select_dtypes(exclude='number').nunique().rename('unique_values').to_frame())


# --- Section (cell 6) ---
# - C controls how strongly the model penalises mistakes.
# - Gamma controls the influence of training points in kernels that use it.
