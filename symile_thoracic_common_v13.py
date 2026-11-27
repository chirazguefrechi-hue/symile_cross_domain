"""Shared utilities for the thoracic domain (CheXpert labels, masked loss)."""
import numpy as np
import pandas as pd

THORACIC = ["Pneumonia", "Edema", "Pleural Effusion"]
THORACIC_SHORT = ["PNA", "EDEMA", "EFFUSION"]
BLANK_CODE = -2.0

def load_raw_codes(csv_path):
    df = pd.read_csv(csv_path, low_memory=False)
    df["hadm_id"] = df["hadm_id"].astype(np.int64)
    assert df["hadm_id"].is_unique, "hadm_id dupliqués dans symile_mimic_data.csv"
    for c in THORACIC:
        assert c in df.columns, f"Colonne CheXpert absente : {c}"
    raw = df[["hadm_id"] + THORACIC].set_index("hadm_id")
    return raw.fillna(BLANK_CODE).astype(np.float32)

def primary_labels(raw_codes):
    y = np.where(raw_codes == 1, 1.0, 0.0).astype(np.float32)
    y[raw_codes == -1] = np.nan
    return y

def explicit_labels(raw_codes):
    y = np.full(raw_codes.shape, np.nan, dtype=np.float32)
    y[raw_codes == 1] = 1.0
    y[raw_codes == 0] = 0.0
    return y

def attach_thoracic_labels(ds, table, name):
    missing = [h for h in ds.hadm_ids if h not in table.index]
    assert not missing, f"[{name}] {len(missing)} admissions absentes de symile_mimic_data.csv"
    raw = table.loc[ds.hadm_ids].to_numpy(dtype=np.float32)
    ds.raw_codes = raw
    ds.labels = primary_labels(raw)
    print(f"   [{name}] labels thoraciques ({len(ds.labels):,} admissions) :")
    for i, n in enumerate(THORACIC):
        col = ds.labels[:, i]
        kept = ~np.isnan(col)
        print(f"      {n:17s} positifs={int(np.nansum(col)):5d} "
              f"({np.nansum(col)/kept.sum()*100:5.1f}% des conservés) | "
              f"exclus (incertains)={int((~kept).sum()):4d}")
    return ds

def pos_weights(labels, max_weight=20.0):
    import torch
    w = []
    for c in range(labels.shape[1]):
        col = labels[:, c]
        col = col[~np.isnan(col)]
        n_pos = col.sum()
        w.append(min(float((len(col) - n_pos) / max(n_pos, 1)), max_weight))
    return torch.tensor(w, dtype=torch.float32)

def make_masked_bce(pos_weight):
    import torch
    import torch.nn as nn

    class MaskedBCE(nn.Module):

        def __init__(self, pw):
            super().__init__()
            self.register_buffer("pw", pw)

        def forward(self, logits, targets):
            mask = ~torch.isnan(targets)
            t = torch.nan_to_num(targets, nan=0.0)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, t, pos_weight=self.pw, reduction="none")
            return (loss * mask).sum() / mask.sum().clamp(min=1)

    return MaskedBCE(pos_weight)

def masked_macro_auroc(targets, preds):
    from sklearn.metrics import roc_auc_score
    aucs = []
    for c in range(targets.shape[1]):
        m = ~np.isnan(targets[:, c])
        y = targets[m, c]
        if m.sum() > 0 and 0 < y.sum() < len(y):
            aucs.append(roc_auc_score(y, preds[m, c]))
    return float(np.mean(aucs)) if aucs else 0.0

def patch_v12_for_masked_labels(T):
    T.macro_auroc = masked_macro_auroc
