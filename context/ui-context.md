# UI Context

## Not Applicable

This project has **no user interface**. It is a Python research pipeline:
- Command-line scripts (`preprocess_eeg.py`, `compare_eeg.py`, `Visual_Diff.py`)
- Jupyter notebooks (`.ipynb` files)
- All visual output is matplotlib/Seaborn figures saved as `.png` or shown inline in notebooks

## Visualization Standards

- **Topomaps**: MNE `plot_topomap()` with `cmap="viridis"` — used in `compare_eeg.py`
- **ROC curves**: matplotlib, saved to `results_bilstm/roc_curve_best_fold.png`
- **Confusion matrices**: matplotlib `imshow` with `cmap=plt.cm.Blues`
- **PSD plots**: MNE `plot_psd()` or matplotlib
- **Time-domain plots**: MNE `raw.plot()` or matplotlib with grid, legend, axis labels
- **Box plots**: seaborn `boxplot` with `palette="Set2"`

## Output Files

All model evaluation figures are saved to the `results_bilstm/` directory (when the notebook is run).
