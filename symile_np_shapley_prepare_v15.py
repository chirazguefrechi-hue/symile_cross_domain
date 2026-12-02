"""Copy the Trimodal-NoSymile test predictions into the no-pretraining Shapley folder, where they serve as the trimodal coalition."""
import sys as _sys
for _st in (_sys.stdout, _sys.stderr):
    try:
        _st.reconfigure(encoding="utf-8")
    except Exception:
        pass
import argparse
import importlib.util
import os
import shutil
from importlib.machinery import SourceFileLoader

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="np_shap")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    a = ap.parse_args()

    path = os.path.join(HERE, "symile_trimodal_train_hf_af_ihd_v15.py")
    loader = SourceFileLoader("train_v12", path)
    spec = importlib.util.spec_from_loader("train_v12", loader)
    T = importlib.util.module_from_spec(spec)
    loader.exec_module(T)

    for sub, suffix in (("seeds_v13", ""), ("seeds_thoracic_v13", "_thoracic")):
        src_dir = os.path.join(T.MODEL_SAVE_DIR, sub)
        dst_dir = os.path.join(T.MODEL_SAVE_DIR, a.tag, sub)
        os.makedirs(dst_dir, exist_ok=True)
        for s in a.seeds:
            src = os.path.join(src_dir, f"test_Trimodal_NoPretrain{suffix}_seed{s}.npz")
            if not os.path.exists(src):
                raise FileNotFoundError(src)
            for name in (f"test_Trimodal_NoPretrain{suffix}_seed{s}.npz", f"test_Trimodal{suffix}_seed{s}.npz"):
                shutil.copyfile(src, os.path.join(dst_dir, name))
                print(f"copié : {os.path.join(dst_dir, name)}")


if __name__ == "__main__":
    main()
