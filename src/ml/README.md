# ESG ML Module

## Quick Start (3 commands)

```bash
# 1. Download & merge the real FinBERT-ESG datasets (~14,000 labelled sentences)
pip install datasets pandas scikit-learn
python src/ml/download_esg_dataset.py

# 2. Train the classifier on the merged dataset
python src/ml/train_esg_classifier.py

# 3. Start the platform — classifier is loaded automatically
docker-compose up --build
```

---

## Files

| File | Purpose |
|------|---------|
| `esg_classifier.py` | Core classifier — singleton loaded by FastAPI at startup |
| `train_esg_classifier.py` | Training script (run after downloading data) |
| `download_esg_dataset.py` | Downloads FinBERT-ESG datasets and merges into one CSV |

---

## Dataset Sources

| Dataset | Rows | Classes |
|---------|------|---------|
| `yiyanghkust/finbert-esg` | ~2,000 | E / S / G / None |
| `yiyanghkust/finbert-esg-9-categories` | ~14,000 | 9 → collapsed to E / S / G |
| **Merged output** | **~14,000+** | **Environmental / Social / Governance** |

The 9-category labels are collapsed as:
- **Environmental** ← Climate Change, Natural Capital, Pollution & Waste
- **Social** ← Human Capital, Product Liability, Community Relations
- **Governance** ← Corporate Governance, Business Ethics & Values
- `None` rows are dropped

---

## Expected Performance (on ~14k rows)

| Metric | Seed data (115 rows) | Full dataset (~14k rows) |
|--------|----------------------|--------------------------|
| Test accuracy | ~57% | ~85–92% |
| CV accuracy | ~66% | ~87–91% |

---

## Model Artefacts

Saved to `data/ml_models/` after training:
- `tfidf_vectorizer.pkl` — fitted TF-IDF vectorizer (50k features, bigrams)
- `esg_classifier.pkl` — trained Logistic Regression model

These are loaded automatically by the API on startup.
If they don't exist, the API trains from `data/training_data/esg_training_data.csv`.
