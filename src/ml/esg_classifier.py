"""
ESG Category Classifier
Uses TF-IDF vectorization + Logistic Regression to classify text into
Environmental, Social, or Governance categories.

The model is trained on a curated ESG dataset and saved to disk.
At startup, the pipeline loads the pre-trained model. If no model file
is found, it trains automatically from the bundled dataset.
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
_MODULE_DIR = Path(__file__).parent
_PROJECT_ROOT = _MODULE_DIR.parent.parent          # repo root
_MODEL_DIR = _PROJECT_ROOT / "data" / "ml_models"
_MODEL_PATH = _MODEL_DIR / "esg_classifier.pkl"
_VECTORIZER_PATH = _MODEL_DIR / "tfidf_vectorizer.pkl"
_TRAINING_DATA_PATH = _PROJECT_ROOT / "data" / "training_data" / "esg_training_data.csv"

# ── Label map ──────────────────────────────────────────────────────────────────
LABEL_MAP = {0: "Environmental", 1: "Social", 2: "Governance"}
REVERSE_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


class ESGClassifier:
    """
    ESG category classifier backed by TF-IDF + Logistic Regression.

    Usage
    -----
    >>> clf = ESGClassifier()
    >>> result = clf.predict("The company reduced its carbon emissions by 30%.")
    >>> result
    {'label': 'Environmental', 'confidence': 0.92, 'probabilities': {...}}
    """

    def __init__(self, model_path: Optional[Path] = None, vectorizer_path: Optional[Path] = None):
        self.model_path = Path(model_path) if model_path else _MODEL_PATH
        self.vectorizer_path = Path(vectorizer_path) if vectorizer_path else _VECTORIZER_PATH
        self._model = None
        self._vectorizer = None
        self._loaded = False
        self._load_or_train()

    # ── Public API ─────────────────────────────────────────────────────────────

    def predict(self, text: str) -> Dict:
        """
        Classify a single text snippet.

        Returns
        -------
        dict with keys:
            label        – predicted ESG category (str)
            confidence   – probability of the predicted class (float)
            probabilities – full class probability dict
        """
        self._ensure_loaded()
        features = self._vectorizer.transform([self._preprocess(text)])
        label_idx: int = self._model.predict(features)[0]
        proba: np.ndarray = self._model.predict_proba(features)[0]

        return {
            "label": LABEL_MAP[label_idx],
            "confidence": float(round(float(proba[label_idx]), 4)),
            "probabilities": {
                LABEL_MAP[i]: float(round(float(p), 4)) for i, p in enumerate(proba)
            },
        }

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Classify a list of text snippets efficiently (single vectoriser call)."""
        self._ensure_loaded()
        cleaned = [self._preprocess(t) for t in texts]
        features = self._vectorizer.transform(cleaned)
        label_indices: np.ndarray = self._model.predict(features)
        probas: np.ndarray = self._model.predict_proba(features)

        results = []
        for idx, proba in zip(label_indices, probas):
            results.append(
                {
                    "label": LABEL_MAP[idx],
                    "confidence": float(round(float(proba[idx]), 4)),
                    "probabilities": {
                        LABEL_MAP[i]: float(round(float(p), 4)) for i, p in enumerate(proba)
                    },
                }
            )
        return results

    def is_ready(self) -> bool:
        return self._loaded

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _ensure_loaded(self):
        if not self._loaded:
            raise RuntimeError("ESGClassifier is not loaded. Check logs for training errors.")

    def _preprocess(self, text: str) -> str:
        """Lowercase + strip; extend here for stemming/stop-word removal if needed."""
        return text.lower().strip()

    def _load_or_train(self):
        """Try to load a saved model; fall back to training from the bundled dataset."""
        if self.model_path.exists() and self.vectorizer_path.exists():
            try:
                self._load_model()
                logger.info("ESG classifier loaded from disk: %s", self.model_path)
                return
            except Exception as exc:
                logger.warning("Failed to load saved model (%s) – retraining.", exc)

        logger.info("No saved model found – training ESG classifier now …")
        self._train()

    def _load_model(self):
        with open(self.vectorizer_path, "rb") as fh:
            self._vectorizer = pickle.load(fh)
        with open(self.model_path, "rb") as fh:
            self._model = pickle.load(fh)
        self._loaded = True

    def _train(self):
        """Train TF-IDF + Logistic Regression on the ESG training CSV."""
        try:
            import pandas as pd
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import classification_report

            # ── Load data ──────────────────────────────────────────────────────
            if _TRAINING_DATA_PATH.exists():
                df = pd.read_csv(_TRAINING_DATA_PATH)
                logger.info("Loaded training data from %s (%d rows)", _TRAINING_DATA_PATH, len(df))
            else:
                logger.warning("Training CSV not found – using built-in seed data.")
                df = pd.DataFrame(_SEED_DATA, columns=["text", "label"])

            df = df.dropna(subset=["text", "label"])
            df["text"] = df["text"].str.lower().str.strip()
            df["label_idx"] = df["label"].map(REVERSE_LABEL_MAP)
            df = df.dropna(subset=["label_idx"])
            df["label_idx"] = df["label_idx"].astype(int)

            X = df["text"].tolist()
            y = df["label_idx"].tolist()

            # ── Split ─────────────────────────────────────────────────────────
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            # ── Vectorise ─────────────────────────────────────────────────────
            n_samples = len(X_train)
            max_feat   = 50_000 if n_samples > 5_000 else 10_000
            min_df_val = 3      if n_samples > 5_000 else 2
            solver     = "saga" if n_samples > 5_000 else "lbfgs"

            vectorizer = TfidfVectorizer(
                max_features=max_feat,
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=min_df_val,
                strip_accents="unicode",
                analyzer="word",
            )
            X_train_vec = vectorizer.fit_transform(X_train)
            X_test_vec = vectorizer.transform(X_test)

            # ── Train ─────────────────────────────────────────────────────────
            model = LogisticRegression(
                max_iter=1000,
                C=1.0,
                class_weight="balanced",
                    solver="lbfgs",
                random_state=42,
            )
            model.fit(X_train_vec, y_train)

            # ── Evaluate ──────────────────────────────────────────────────────
            y_pred = model.predict(X_test_vec)
            report = classification_report(
                y_test, y_pred, target_names=list(LABEL_MAP.values())
            )
            logger.info("ESG Classifier training complete.\n%s", report)

            # ── Persist ───────────────────────────────────────────────────────
            _MODEL_DIR.mkdir(parents=True, exist_ok=True)
            with open(self.vectorizer_path, "wb") as fh:
                pickle.dump(vectorizer, fh)
            with open(self.model_path, "wb") as fh:
                pickle.dump(model, fh)
            logger.info("Model saved to %s", self.model_path)

            self._vectorizer = vectorizer
            self._model = model
            self._loaded = True

        except Exception as exc:
            logger.error("ESG classifier training failed: %s", exc, exc_info=True)
            self._loaded = False


# ── Built-in seed data (used if training CSV is missing) ──────────────────────
# 30 examples per class – enough to bootstrap a usable model for small demos.
# Replace with the full training CSV for production accuracy.
_SEED_DATA: List[Tuple[str, str]] = [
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


# ── Singleton ─────────────────────────────────────────────────────────────────
# Initialised once at import time; shared across the FastAPI application.
esg_classifier = ESGClassifier()
