"""Run a pipeline script on a variant (other pretraining seed or checkpoint) in its own output folder."""
import sys as _sys
for _st in (_sys.stdout, _sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass
import argparse
import importlib.util
import os
import sys
from importlib.machinery import SourceFileLoader

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_NAME = "symile_trimodal_train_hf_af_ihd_v15.py"


def _load_file(name, path):
    loader = SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def _no_load(self, *args, **kwargs):
    return None


def disable_pretrained_loading(T):
    for obj in list(vars(T).values()):
        if isinstance(obj, type) and hasattr(obj, "load_pretrained_encoders"):
            obj.load_pretrained_encoders = _no_load


def disable_lab_presence(T, seed=20261127):
    import numpy as np
    import torch

    def _load_lab(self, npy_idx):
        if getattr(self, "miss_npy", None) is None:
            src = getattr(self.labs_npy, "filename", None)
            self.miss_npy = T.load_missingness(str(src), self.labs_npy.shape)
        if not hasattr(self, "_abl_hi"):
            n = min(len(self.labs_npy), 2000)
            sample = np.asarray(self.labs_npy[:n], dtype=np.float32)
            obs = np.asarray(self.miss_npy[:n], dtype=np.float32) > 0.5
            self._abl_hi = 100.0 if np.nanmax(sample[obs]) > 1.5 else 1.0
        raw = self.labs_npy[npy_idx].astype(np.float32)
        present = np.asarray(self.miss_npy[npy_idx], dtype=np.float32) > 0.5
        rng = np.random.default_rng(seed + int(npy_idx))
        fill = (rng.random(raw.shape) * self._abl_hi).astype(np.float32)
        vals = np.where(present, raw, fill)
        lab_vec = np.concatenate([vals, np.zeros_like(vals)])
        return torch.tensor(lab_vec, dtype=torch.float32)

    T.TrimodalDataset._load_lab = _load_lab


def make_override(tag, pretrain_ckpt, pretrain_seed, no_pretrain=False, no_lab_presence=False):
    def apply(T):
        v15 = T.MODEL_SAVE_DIR if not hasattr(T, "_VARIANT_ROOT") else T._VARIANT_ROOT
        T._VARIANT_ROOT = v15
        run_dir = os.path.join(v15, tag)
        os.makedirs(run_dir, exist_ok=True)
        T.MODEL_SAVE_DIR = run_dir
        if pretrain_ckpt:
            ck = pretrain_ckpt if os.path.isabs(pretrain_ckpt) else os.path.join(v15, pretrain_ckpt)
        else:
            ck = os.path.join(run_dir, "model_pretrain_symile_v15.pth")
        T.MODEL_PRETRAIN_PATH = ck
        T.RESULTS_SAVE_PATH = os.path.join(run_dir, "results_symile_cardiac_val_v15.json")
        if pretrain_seed is not None:
            orig = T.set_seeds

            def set_seeds(seed=42):
                return orig(pretrain_seed if seed == 42 else seed)

            T.set_seeds = set_seeds
        if no_pretrain:
            disable_pretrained_loading(T)
        if no_lab_presence:
            disable_lab_presence(T)
            print("[variant] labos sans indicateurs de présence (valeurs manquantes tirées au hasard, indicateurs à 0)")
        print(f"[variant] tag={tag} | dossier={run_dir}"
              + (" | sans pré-entraînement (CXR ImageNet, ECG et labos aléatoires)" if no_pretrain else ""))
        print(f"[variant] checkpoint de pré-entraînement={ck}"
              + (f" | graine de pré-entraînement={pretrain_seed}" if pretrain_seed is not None else ""))
        return T
    return apply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="sous-dossier de sortie dans v15")
    ap.add_argument("--pretrain-ckpt", default=None,
                    help="checkpoint de pré-entraînement (relatif au dossier v15 ou absolu)")
    ap.add_argument("--pretrain-seed", type=int, default=None,
                    help="graine utilisée à la place de 42 pour le pré-entraînement")
    ap.add_argument("--no-pretrain", action="store_true",
                    help="n'initialise aucun encodeur avec le checkpoint (même initialisation que Trimodal-NoSymile)")
    ap.add_argument("--no-lab-presence", action="store_true",
                    help="retire l'information de présence des labos (indicateurs à 0, manquants tirés au hasard)")
    ap.add_argument("script", help="script du pipeline à lancer")
    ap.add_argument("args", nargs=argparse.REMAINDER, help="arguments du script")
    a = ap.parse_args()

    override = make_override(a.tag, a.pretrain_ckpt, a.pretrain_seed, a.no_pretrain, a.no_lab_presence)
    target = a.script if os.path.isabs(a.script) else os.path.join(HERE, a.script)
    if not os.path.isfile(target):
        raise FileNotFoundError(f"Script introuvable : {target}")

    sys.argv = [target] + [x for x in a.args if x != "--"]

    if os.path.basename(target) == BASE_NAME:
        T = override(_load_file("train_v12", target))
        if os.path.exists(T.MODEL_PRETRAIN_PATH):
            raise SystemExit(f"{T.MODEL_PRETRAIN_PATH} existe déjà (supprimer pour relancer).")
        return T.main()

    mod = _load_file("variant_target", target)
    if not hasattr(mod, "_load"):
        raise SystemExit(f"{os.path.basename(target)} ne peut pas être lancé en variante.")
    orig_load = mod._load

    def _load(name, path):
        m = orig_load(name, path)
        if os.path.basename(path) == BASE_NAME:
            m = override(m)
        return m

    mod._load = _load
    if a.no_pretrain and hasattr(mod, "build_ecglab_model"):
        orig_build = mod.build_ecglab_model

        def build_ecglab_model(*args, **kwargs):
            cls = orig_build(*args, **kwargs)
            cls.load_pretrained_encoders = _no_load
            return cls

        mod.build_ecglab_model = build_ecglab_model
    return mod.main()


if __name__ == "__main__":
    main()
