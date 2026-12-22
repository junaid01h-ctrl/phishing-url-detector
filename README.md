# Phishing URL Detector

Streamlit + scikit-learn phishing URL classifier (`features.py` handles parsing and safe fallbacks).

- Random Forest on 60k PhiUSIIL sample (12k test): 0.9950 acc, 0.9941 F1, 0.9975 ROC-AUC.
- Caveat: URL text only—won't catch every lookalike HTTPS site or redirect.

![Confusion Matrix](confusion_matrix.png)
![Feature Importance](feature_importance.png)