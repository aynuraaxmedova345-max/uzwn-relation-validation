# Hybrid Relation Validation for UzWordNet (anonymous release)

Data and code for the paper *Hybrid Relation Validation for Low-Resource WordNets:
Enriching UzWordNet with Student-Proposed Relations*.

## Contents
| Path | What |
|---|---|
| `data/gold_500.csv` | 500 student-proposed relation claims with final expert-adjudicated label (`YAKUNIY BAHO`, binary `label`), relation type, prior tier (`Daraja`: High/Review/Low), 21 evidence features, CV `fold`, and feature-model OOF probabilities. Source files are pseudonymised (`S01`…). |
| `data/weak_train.csv` | 13,775 weakly supervised training pairs (positives from student files; reversed-relation and random negatives). |
| `results/*.csv` | Out-of-fold predictions: TahrirchiBERT (+weak / no weak), XLM-R, Qwen2.5-14B few-shot. `Model_natijalari.xlsx` = summary. |
| `annotation/` | Annotator template and guidelines (labels: TO'G'RI / NOTO'G'RI / TESKARI / BILMAYMAN). |
| `code/` | `features.py`, `make_gold.py`, `train_cv.py` (feature models, 5-fold CV, seed 2026); notebooks for cross-encoder and Qwen baselines (Colab/Kaggle, T4). |

## Reproduce
```
pip install pandas scikit-learn
python code/train_cv.py        # feature baselines (LogReg / RF), 5-fold CV
```
Cross-encoder and LLM notebooks: open in Colab (GPU), upload `data/gold_500.csv` and `data/weak_train.csv`.

## Not included
- **Dictionary glosses.** Word definitions come from *O'zbek tilining izohli lug'ati*; they are removed from the public files for copyright reasons. Gloss-dependent features and the models that read glosses therefore need the glosses to be re-attached from a licensed copy of the dictionary.
- Student names, annotator identities and raw annotator files (annotators appear only as anonymous IDs in the paper).

## License
Code MIT, data CC BY 4.0 (see `LICENSE`).

## Citation
Will be added after the review period.
