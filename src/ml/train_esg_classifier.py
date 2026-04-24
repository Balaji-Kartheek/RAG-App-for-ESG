#!/usr/bin/env python3
"""
train_esg_classifier.py
=======================
Standalone training script for the ESG text classifier.

Usage
-----
    # Train using the bundled seed data (no CSV needed):
    python train_esg_classifier.py

    # Train on a custom CSV:
    python train_esg_classifier.py --data path/to/esg_data.csv

    # Specify custom output directory:
    python train_esg_classifier.py --model-dir models/

CSV FORMAT
----------
The CSV must contain at least two columns:
    text  – the raw ESG text snippet
    label – one of: Environmental, Social, Governance

Example row:
    "The company reduced carbon emissions by 30%","Environmental"

Run this script once before starting the API, or let the API
auto-train on first startup (slower at cold start).
"""

import argparse
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("esg_trainer")

# ── Constants ─────────────────────────────────────────────────────────────────
LABEL_MAP = {0: "Environmental", 1: "Social", 2: "Governance"}
REVERSE_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

_SCRIPT_DIR = Path(__file__).parent
_PROJECT_ROOT = _SCRIPT_DIR.parent.parent
_DEFAULT_MODEL_DIR = _PROJECT_ROOT / "data" / "ml_models"
_DEFAULT_DATA_PATH = _PROJECT_ROOT / "data" / "training_data" / "esg_training_data.csv"


# ── Built-in seed data ────────────────────────────────────────────────────────
# Used when no CSV is provided.  Extend this list for better accuracy.
SEED_DATA: List[Tuple[str, str]] = [
    # Environmental
    ("The company reduced its greenhouse gas emissions by 30% compared to the baseline year.", "Environmental"),
    ("Renewable energy now accounts for 60% of our total electricity consumption.", "Environmental"),
    ("We have committed to achieving net-zero carbon emissions by 2040.", "Environmental"),
    ("Water consumption across manufacturing facilities decreased by 15% this year.", "Environmental"),
    ("Total waste sent to landfill was reduced by 40% through recycling programs.", "Environmental"),
    ("Scope 3 emissions from the supply chain are measured and disclosed annually.", "Environmental"),
    ("The company planted 500,000 trees as part of its reforestation initiative.", "Environmental"),
    ("Energy efficiency improvements resulted in savings of 10 GWh per annum.", "Environmental"),
    ("Biodiversity impact assessments are conducted for all new construction projects.", "Environmental"),
    ("We transitioned our fleet to fully electric vehicles, eliminating tailpipe emissions.", "Environmental"),
    ("Carbon offset credits were purchased to neutralise unavoidable emissions.", "Environmental"),
    ("Air quality monitoring at factory sites showed compliance with all regulatory limits.", "Environmental"),
    ("Stormwater management systems were upgraded to prevent run-off contamination.", "Environmental"),
    ("The company set a science-based target aligned with a 1.5°C global warming pathway.", "Environmental"),
    ("Solar panels installed on rooftops generate 20% of the facility's annual electricity.", "Environmental"),
    ("Chemical waste disposal procedures comply with the Basel Convention requirements.", "Environmental"),
    ("Life-cycle assessments were completed for all major product lines.", "Environmental"),
    ("Climate risk scenarios based on TCFD recommendations were modelled this year.", "Environmental"),
    ("Nitrogen oxide and sulphur dioxide emissions from production fell below legal thresholds.", "Environmental"),
    ("The firm's environmental management system is certified to ISO 14001.", "Environmental"),
    ("Deforestation-free supply chains are verified through satellite monitoring.", "Environmental"),
    ("Plastic packaging was replaced with biodegradable materials across all product lines.", "Environmental"),
    ("The annual environmental report discloses all material ecological impacts.", "Environmental"),
    ("Carbon intensity per unit of revenue improved by 12% year-on-year.", "Environmental"),
    ("Fugitive emissions from refrigeration equipment were measured and minimised.", "Environmental"),
    ("Ocean plastic removal partnerships contributed to cleaner coastal ecosystems.", "Environmental"),
    ("Effluent treatment plants upgraded to meet new water quality discharge standards.", "Environmental"),
    ("The carbon budget for 2030 has been approved by the board of directors.", "Environmental"),
    ("Progress against GHG reduction targets is independently verified each year.", "Environmental"),
    ("Thermal insulation upgrades reduced heating energy demand by 25%.", "Environmental"),
    # Social
    ("Employee diversity improved: women now represent 45% of the workforce.", "Social"),
    ("The company launched a mental health support programme for all employees.", "Social"),
    ("Zero incidents of workplace fatalities were recorded during the reporting period.", "Social"),
    ("Community investment programmes reached 200,000 beneficiaries this year.", "Social"),
    ("The living wage standard has been adopted for all direct employees globally.", "Social"),
    ("Training hours per employee averaged 40 hours, up from 32 hours last year.", "Social"),
    ("Supplier audits confirmed zero instances of child labour in the supply chain.", "Social"),
    ("Parental leave policy was extended to 26 weeks for all genders.", "Social"),
    ("Disability inclusion initiatives led to a 10% increase in disabled employee hires.", "Social"),
    ("Customer satisfaction scores rose to 87% following service quality improvements.", "Social"),
    ("Collective bargaining agreements cover 70% of the manufacturing workforce.", "Social"),
    ("A new whistleblower hotline received and resolved 45 reports during the year.", "Social"),
    ("Health and safety training was completed by 99% of operational staff.", "Social"),
    ("The gender pay gap was reduced from 12% to 8% through targeted pay reviews.", "Social"),
    ("Human rights due diligence was extended to Tier-2 suppliers for the first time.", "Social"),
    ("Volunteer days donated by employees totalled 12,000 hours across 60 charities.", "Social"),
    ("A digital literacy programme was provided to 5,000 community members.", "Social"),
    ("Ergonomic workplace assessments reduced musculoskeletal injury rates by 20%.", "Social"),
    ("The company achieved a score of 85 in the Disability Equality Index.", "Social"),
    ("Retention rate improved to 92% following introduction of flexible working policies.", "Social"),
    ("Supplier diversity spend reached 15% of total procurement value.", "Social"),
    ("Anti-harassment training is mandatory for all employees at every level.", "Social"),
    ("Indigenous community consultation was completed before commencing land development.", "Social"),
    ("Product recall procedures ensured consumer safety throughout the recall process.", "Social"),
    ("The modern slavery statement covers all subsidiaries and major supply chains.", "Social"),
    ("Employee engagement survey showed 78% favourable responses, up 5 points.", "Social"),
    ("Access to safe drinking water was provided to 10,000 people in our operating region.", "Social"),
    ("Affordable housing partnerships were funded as part of community development plans.", "Social"),
    ("Diversity in senior leadership increased from 22% to 30% year-on-year.", "Social"),
    ("A responsible marketing policy ensures advertising does not target vulnerable groups.", "Social"),
    # Governance
    ("The board of directors comprises 40% independent non-executive directors.", "Governance"),
    ("An independent audit committee oversees financial reporting and internal controls.", "Governance"),
    ("Executive compensation is linked to ESG performance metrics for the first time.", "Governance"),
    ("The company adopted a robust anti-bribery and corruption policy this year.", "Governance"),
    ("All material related-party transactions are disclosed in the annual report.", "Governance"),
    ("The risk management framework was reviewed and updated by the board in Q2.", "Governance"),
    ("Shareholders received full disclosure of all director remuneration packages.", "Governance"),
    ("An ethics hotline is available to all staff and third parties around the clock.", "Governance"),
    ("Data privacy compliance with GDPR was confirmed by an external auditor.", "Governance"),
    ("Board skills matrix was published to demonstrate diversity of expertise.", "Governance"),
    ("Cybersecurity risk has been elevated to a board-level agenda item.", "Governance"),
    ("The company's tax strategy and effective tax rate are disclosed publicly.", "Governance"),
    ("Whistleblower protections were strengthened following a legislative review.", "Governance"),
    ("Succession planning for the CEO and CFO was completed and documented.", "Governance"),
    ("Internal audit function reported directly to the audit committee this year.", "Governance"),
    ("Regulatory compliance training was completed by 100% of compliance officers.", "Governance"),
    ("The company maintained its ISO 37001 anti-bribery management certification.", "Governance"),
    ("Board evaluation findings led to the appointment of two new independent directors.", "Governance"),
    ("Shareholders approved the say-on-pay resolution with a 92% majority.", "Governance"),
    ("Conflicts of interest disclosures are reviewed by the ethics committee quarterly.", "Governance"),
    ("The company's governance practices were rated AAA by MSCI ESG Ratings.", "Governance"),
    ("Clawback provisions for executive bonuses were introduced in the remuneration policy.", "Governance"),
    ("Political donations policy confirms zero political contributions were made.", "Governance"),
    ("Enterprise risk register is updated quarterly and reviewed by the full board.", "Governance"),
    ("Supply chain compliance programme covers 100% of strategic suppliers.", "Governance"),
    ("Legal entity structure was simplified to improve transparency and oversight.", "Governance"),
    ("Director independence is assessed annually against recognised independence criteria.", "Governance"),
    ("The company published its first integrated report under the IIRC framework.", "Governance"),
    ("Shareholder rights are protected by a single class of ordinary voting shares.", "Governance"),
    ("The nomination committee led a rigorous process to diversify board composition.", "Governance"),
]


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_data(data_path: Path) -> pd.DataFrame:
    if data_path.exists():
        log.info("Loading training data from %s …", data_path)
        df = pd.read_csv(data_path)
        log.info("  Loaded %d rows", len(df))
    else:
        log.warning("No CSV found at %s – falling back to built-in seed data.", data_path)
        df = pd.DataFrame(SEED_DATA, columns=["text", "label"])
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].str.lower().str.strip()
    df["label_idx"] = df["label"].map(REVERSE_LABEL_MAP)
    df = df.dropna(subset=["label_idx"])
    df["label_idx"] = df["label_idx"].astype(int)
    return df


def train(df: pd.DataFrame) -> Tuple[TfidfVectorizer, LogisticRegression, dict]:
    X = df["text"].tolist()
    y = df["label_idx"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    log.info("Train size: %d  |  Test size: %d", len(X_train), len(X_test))

    n_samples = len(X_train)
    # Scale max_features with dataset size
    max_feat = 50_000 if n_samples > 5_000 else 10_000
    min_df_val = 3 if n_samples > 5_000 else 2

    log.info("Vectorizer config: max_features=%d  min_df=%d", max_feat, min_df_val)

    vectorizer = TfidfVectorizer(
        max_features=max_feat,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=min_df_val,
        strip_accents="unicode",
        analyzer="word",
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    # Use saga solver for large datasets (faster convergence)
    solver = "saga" if n_samples > 5_000 else "lbfgs"
    log.info("Using solver: %s", solver)

    model = LogisticRegression(
        max_iter=2000,
        C=1.0,
        class_weight="balanced",
        solver=solver,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=list(LABEL_MAP.values())
    )
    cm = confusion_matrix(y_test, y_pred)

    log.info("\n%s", "=" * 60)
    log.info("TRAINING COMPLETE")
    log.info("Accuracy: %.4f", acc)
    log.info("\nClassification Report:\n%s", report)
    log.info("Confusion Matrix:\n%s", cm)
    log.info("=" * 60)

    # ── Cross-validation ──────────────────────────────────────────────────────
    from sklearn.pipeline import make_pipeline
    pipe = make_pipeline(
        TfidfVectorizer(max_features=max_feat, ngram_range=(1, 2), sublinear_tf=True,
                        min_df=min_df_val, strip_accents="unicode"),
        LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced",
                           solver=solver, random_state=42, n_jobs=-1),
    )
    cv_scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(n_splits=5), scoring="accuracy")
    log.info("5-fold CV accuracy: %.4f ± %.4f", cv_scores.mean(), cv_scores.std())

    metrics = {
        "test_accuracy": float(acc),
        "cv_mean_accuracy": float(cv_scores.mean()),
        "cv_std_accuracy":  float(cv_scores.std()),
        "n_train": len(X_train),
        "n_test":  len(X_test),
        "class_report": report,
        "confusion_matrix": cm.tolist(),
    }
    return vectorizer, model, metrics


def save_artifacts(
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
    model_dir: Path,
):
    model_dir.mkdir(parents=True, exist_ok=True)

    vec_path   = model_dir / "tfidf_vectorizer.pkl"
    model_path = model_dir / "esg_classifier.pkl"

    with open(vec_path, "wb")   as fh: pickle.dump(vectorizer, fh)
    with open(model_path, "wb") as fh: pickle.dump(model, fh)

    log.info("Vectorizer saved → %s", vec_path)
    log.info("Model saved      → %s", model_path)


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train ESG category classifier")
    parser.add_argument(
        "--data",
        type=Path,
        default=_DEFAULT_DATA_PATH,
        help="Path to training CSV (columns: text, label)",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=_DEFAULT_MODEL_DIR,
        help="Directory where trained artefacts are saved",
    )
    args = parser.parse_args()

    log.info("ESG Classifier Training Script")
    log.info("  data path : %s", args.data)
    log.info("  model dir : %s", args.model_dir)

    df = load_data(args.data)
    df = preprocess(df)

    log.info("Label distribution:\n%s", df["label"].value_counts().to_string())

    vectorizer, model, metrics = train(df)
    save_artifacts(vectorizer, model, args.model_dir)

    log.info("Done. Test accuracy: %.2f%%", metrics["test_accuracy"] * 100)
    return 0


if __name__ == "__main__":
    sys.exit(main())
