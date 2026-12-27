# Leakage-free benchmarking of feature selection on seven clinical datasets

Code and results for the paper "Leakage-Free Benchmarking of Feature Selection for Clinical
Classification on Seven Public Datasets" (IJEEEMI submission 489).

## Contents
| Path | What it is |
|---|---|
| `leakage_benchmark.py` | Data loading, pre-processing, SMOTE/SMOTENC, the 7 selectors, the 5 classifiers and every experimental arm |
| `run_all.py` | Resumable runner: `python run_all.py final,base,leak_prep,leak_sel,leak_smote,leak_all,nosmote,classw,smotenc,sens,nested` |
| `analysis_lib.py`, `analysis_main.py` | Statistics (corrected t-test, Holm, BH, TOST, Friedman, Wilcoxon, Jaccard, Kuncheva) and all tables |
| `data/` | The raw public files (see below) |
| `chunks/` | One CSV per arm and dataset: per fold, selector and classifier: metrics, selected subset (bit string), timings; `final__*_preds.npz` hold per-fold predictions and scores |
| `tables/` | Every table of the paper, per-dataset tables for all metrics (`M_*`), `summary.json` |
| `run_log.txt` | Log of the runs |

## Reproduce
```
pip install -r requirements.txt
python run_all.py final,base,leak_prep,leak_sel,leak_smote,leak_all,nosmote,classw,smotenc,sens,nested
python analysis_main.py        # writes tables/ and tables/summary.json
```
Runs skip finished chunks, so an interrupted run can simply be restarted. On a 2-core Intel Xeon 2.10 GHz
machine the full set of arms takes several hours (the binary-PSO wrapper dominates).
Set `DATA_DIR` to read the data from another folder.

## Protocol
* 5x5 repeated stratified CV (`RepeatedStratifiedKFold(5, 5, random_state=42)`, 25 folds); fold seed = 42 + fold index.
* Fitted on the training fold only: median imputation, min-max scaling (test values clipped to [0, 1]), feature selection, SMOTE (k = 5).
  Imputation and scaling are also refitted on every inner training split (arm `final`; arm `base` does not refit).
* Arms: `final` (main analysis), `base`, `leak_prep`, `leak_sel`, `leak_smote`, `leak_all` (leakage ablation),
  `nosmote`, `classw`, `smotenc` (imbalance handling), `sens` (selector settings), `nested` (inner-CV classifier tuning).
* Vertebral Column is also run without `degree_spondylolisthesis` (dataset name `Vertebral noDS`).

## Data (public; place in `data/`)
| File | Source |
|---|---|
| `processed.cleveland.data.csv` | UCI Heart Disease (Cleveland), `processed.cleveland.data` (no header row; `?` = missing) |
| `statlogheart.zip` | UCI Statlog (Heart) |
| `hepatitis.csv` | UCI Hepatitis |
| `hccsurvival.zip` | UCI HCC Survival |
| `ilpd.zip` | UCI ILPD (Indian Liver Patient Dataset) |
| `vertebralcolumn.zip` | UCI Vertebral Column (`column_2C.dat`) |
| WDBC | loaded from scikit-learn (`load_breast_cancer`) |

The raw files are copies of the public repository versions; check each dataset's licence on the UCI page before redistributing.

## Environment
Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1; Intel Xeon 2.10 GHz, 2 CPU cores, no GPU.

## Notes
The original analysis code of the first submission was not retained; this code is a re-implementation of the protocol
described in the paper. It was developed with AI assistance (see the paper's declaration) and checked by the authors.
Re-running a fold reproduces the stored results exactly (same seeds): a three-fold re-run of Hepatitis reproduced the
stored accuracies and subsets identically.

## Citation
Sundaram M, Sreejith S, Keerthiga V, Arthanari T, Ganapathy N, Mahesh R. Leakage-free benchmarking of feature selection for clinical classification on seven public datasets: code and results (v1.0). Zenodo. https://doi.org/10.5281/zenodo.25687093.
