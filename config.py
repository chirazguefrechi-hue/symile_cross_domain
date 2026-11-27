"""Data locations. Edit the two defaults below, or set the environment
variables SYMILE_DATA_ROOT and MIMIC_HOSP_DIR."""
import os

# Folder containing symile_mimic_data.csv, labels.csv and data_npy/{train,val,test}
DATA_ROOT = os.environ.get("SYMILE_DATA_ROOT", r"path\to\symile-mimic")

# MIMIC-IV "hosp" module folder (contains diagnoses_icd.csv.gz)
MIMIC_HOSP_DIR = os.environ.get("MIMIC_HOSP_DIR", r"path\to\mimiciv\hosp")
