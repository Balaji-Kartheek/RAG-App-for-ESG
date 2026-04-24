#!/usr/bin/env python3
"""
download_esg_dataset.py
=======================
Downloads and merges the two FinBERT-ESG datasets from Hugging Face:
  1. yiyanghkust/finbert-esg          (~2,000 sentences, 4 classes)
  2. yiyanghkust/finbert-esg-9-categories  (~14,000 sentences, 9 classes)

The 9-category labels are collapsed into E / S / G as follows:
  Environmental  ← Climate Change, Natural Capital, Pollution & Waste
  Social         ← Human Capital, Product Liability, Community Relations
  Governance     ← Corporate Governance, Business Ethics & Values

"None" rows from the 4-class dataset are dropped (not E/S/G).

Output
------
  data/training_data/esg_training_data.csv   (replaces the seed file)

Usage
-----
  pip install datasets pandas
  python src/ml/download_esg_dataset.py

After this script completes, retrain the classifier:
  python src/ml/train_esg_classifier.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("esg_dataset")

# ── Paths ──────────────────────────────────────────────────────────────────────
_SCRIPT_DIR  = Path(__file__).parent
_PROJECT_ROOT = _SCRIPT_DIR.parent.parent
_OUT_PATH    = _PROJECT_ROOT / "data" / "training_data" / "esg_training_data.csv"

# ── Label mappings ─────────────────────────────────────────────────────────────

# finbert-esg (4-class) → our 3-class
FINBERT_4_MAP = {
    "Environmental": "Environmental",
    "Social":        "Social",
    "Governance":    "Governance",
    "None":          None,           # dropped
}

# finbert-esg-9-categories → our 3-class
FINBERT_9_MAP = {
    "Climate Change":              "Environmental",
    "Natural Capital":             "Environmental",
    "Pollution & Waste":           "Environmental",
    "Human Capital":               "Social",
    "Product Liability":           "Social",
    "Community Relations":         "Social",
    "Corporate Governance":        "Governance",
    "Business Ethics & Values":    "Governance",
    "None":                        None,           # dropped
}


def load_finbert_4() -> pd.DataFrame:
    """Load the 4-class FinBERT-ESG dataset."""
    log.info("Downloading yiyanghkust/finbert-esg …")
    from datasets import load_dataset
    ds = load_dataset("yiyanghkust/finbert-esg", trust_remote_code=True)

    frames = []
    for split in ds:
        df = ds[split].to_pandas()
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    log.info("  Raw rows: %d", len(df))

    # Normalise column names — dataset uses 'text' and 'label' (int or string)
    # Map integer labels if necessary
    if df["label"].dtype in ("int64", "int32"):
        label_feature = ds[list(ds.keys())[0]].features["label"]
        int_to_str = {i: label_feature.int2str(i) for i in range(label_feature.num_classes)}
        df["label"] = df["label"].map(int_to_str)

    df["label"] = df["label"].map(FINBERT_4_MAP)
    df = df.dropna(subset=["label"])
    df = df[["text", "label"]].drop_duplicates(subset=["text"])
    log.info("  After filtering 'None' rows: %d", len(df))
    return df


def load_finbert_9() -> pd.DataFrame:
    """Load the 9-category FinBERT-ESG dataset and collapse to 3 classes."""
    log.info("Downloading yiyanghkust/finbert-esg-9-categories …")
    from datasets import load_dataset
    ds = load_dataset("yiyanghkust/finbert-esg-9-categories", trust_remote_code=True)

    frames = []
    for split in ds:
        df = ds[split].to_pandas()
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    log.info("  Raw rows: %d", len(df))

    if df["label"].dtype in ("int64", "int32"):
        label_feature = ds[list(ds.keys())[0]].features["label"]
        int_to_str = {i: label_feature.int2str(i) for i in range(label_feature.num_classes)}
        df["label"] = df["label"].map(int_to_str)

    df["label"] = df["label"].map(FINBERT_9_MAP)
    df = df.dropna(subset=["label"])
    df = df[["text", "label"]].drop_duplicates(subset=["text"])
    log.info("  After collapsing to E/S/G and dropping 'None': %d", len(df))
    return df


def merge_and_save(df4: pd.DataFrame, df9: pd.DataFrame) -> pd.DataFrame:
    """Merge both datasets, deduplicate, shuffle, and save."""
    df = pd.concat([df4, df9], ignore_index=True)
    df = df.drop_duplicates(subset=["text"])
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].str.strip()
    df = df[df["text"].str.len() > 10]          # drop near-empty strings
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    _OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(_OUT_PATH, index=False)

    log.info("=" * 60)
    log.info("MERGED DATASET SAVED → %s", _OUT_PATH)
    log.info("Total rows : %d", len(df))
    log.info("Label distribution:\n%s", df["label"].value_counts().to_string())
    log.info("=" * 60)
    return df


def main():
    try:
        import datasets  # noqa: F401
    except ImportError:
        log.error(
            "The 'datasets' library is not installed.\n"
            "Run:  pip install datasets pandas\n"
            "Then re-run this script."
        )
        sys.exit(1)

    df4 = load_finbert_4()
    df9 = load_finbert_9()
    merge_and_save(df4, df9)

    log.info("Next step → retrain the classifier:")
    log.info("  python src/ml/train_esg_classifier.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
