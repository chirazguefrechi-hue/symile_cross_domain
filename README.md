# Trimodal contrastive pretraining and modality contributions

Code for the article *Trimodal Contrastive Pretraining and Modality
Contributions Across Cardiac and Thoracic Diagnostic Tasks*
(C. Guefrechi, R. Ejbali).

The code pretrains chest radiograph, ECG, and laboratory encoders on
Symile-MIMIC with the Symile objective (and a pairwise CLIP control),
fine-tunes all modality subsets for cardiac (HF, AF, IHD) and thoracic
(pneumonia, edema, pleural effusion) classification, and estimates
modality contributions with exact Shapley values and patient-level
bootstrap confidence intervals.

## Data

The data are **not** included. Symile-MIMIC, MIMIC-IV, and MIMIC-CXR are
available to credentialed users on PhysioNet under their data use
agreements. Trained weights and admission-level predictions are derived
from these data and are not distributed here.

Data locations are set in `config.py` (edit the two defaults, or set the
environment variables `SYMILE_DATA_ROOT` and `MIMIC_HOSP_DIR`):
- `SYMILE_DATA_ROOT`: folder with the Symile-MIMIC metadata table
  (`symile_mimic_data.csv`) and arrays (`data_npy/{train,val,test}`);
  `labels.csv` is written there by `labels_icd9_icd10_fixed.py`;
- `MIMIC_HOSP_DIR`: MIMIC-IV `hosp` folder (`diagnoses_icd.csv.gz`).

Outputs (checkpoints, predictions, results) are written to
`SYMILE_DATA_ROOT/v15/`.

## Installation

```
pip install -r requirements.txt
```

## Running the pipeline

The order of the scripts is given in `RUN_ORDER.txt`:
1. labels: `labels_icd9_icd10_fixed.py`
2. Symile pretraining, then CLIP control: `symile_trimodal_train_hf_af_ihd_v15.py`, `symile_clip_pretrain_v15.py`
3. fine-tuning (cardiac, thoracic, non-pretrained control)
4. test inference, Shapley analysis and contrasts, tables
5. calibration (with bootstrap confidence intervals), linear probing, figures

`run_v15_rest.ps1` chains steps 4-5 on Windows.

Additional analyses:
- fine-tuning of the trimodal model initialized from the CLIP checkpoint: `run_v15_clipft.ps1`
- two additional pretraining seeds per objective with linear probes (and, with `-WithFinetune`,
  trimodal fine-tuning from each checkpoint): `run_v15_pretrain_seeds.ps1` (optional; not reported in the article)

- Shapley analysis with non-pretrained arms: `run_v15_np_shapley.ps1`
- laboratory input without presence indicators: `run_v15_lab_ablation.ps1`

All use `symile_run_variant_v15.py`, which runs an unchanged pipeline script with another
pretraining seed or checkpoint and writes its outputs to a separate subfolder.

## Naming

The control called Trimodal-NoSymile in the article (trimodal model without
multimodal pretraining) is the arm `Trimodal-NoPretrain` in the code.

## Figures and tables of the article

| Item | Script | Input |
|---|---|---|
| Figure 2 (macro-AUROC of every arm) | `make_fig3_transfer_v15.py` | `09_results_tables.log` |
| Figure 3 (Shapley values, dominance) | `make_results_figure_v14.py` | `results_thoracic_TEST_v13.json` |
| Figure 4 (label efficiency) | `make_fig4_label_efficiency_v15.py` | folder with the probe JSON files and `09_results_tables.log` |
| Tables 4-7 (performance, contrasts, calibration, linear probes) | `make_tables.py` | folder with the logs and JSON files of steps 4-5 |

`make_tables.py` writes the LaTeX rows of the four result tables to `tables.tex`.

## Citation

The reference will be added once the article is published.

## License

MIT License; see `LICENSE`.
