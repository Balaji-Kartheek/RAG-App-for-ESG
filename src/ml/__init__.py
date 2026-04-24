"""
ESG ML Classification Module
Provides TF-IDF + Logistic Regression classifier for ESG text categorization.
"""
from .esg_classifier import ESGClassifier, esg_classifier

__all__ = ["ESGClassifier", "esg_classifier"]
