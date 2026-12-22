# Phishing URL Detector

Streamlit + scikit-learn phishing URL classifier (`features.py` handles parsing and safe fallbacks).

- Random Forest on 60k PhiUSIIL sample (12k test): 0.9950 acc, 0.9941 F1, 0.9975 ROC-AUC.
- Caveat: URL text only—won't catch every lookalike HTTPS site or redirect.

![Confusion Matrix](confusion_matrix.png)
![Feature Importance](feature_importance.png)


## Dataset
This project uses the **UCI PhiUSIIL Phishing URL Dataset** (saved locally at `data/urls.csv`, excluded from Git due to file size).

1. Download the dataset from the UCI Machine Learning Repository (search for **PhiUSIIL Phishing URL Dataset**).
2. Place the CSV inside `URL_detector_project/data/` and rename it to `urls.csv`.
3. Re-run `python train.py` if you need to regenerate `model.pkl` and the plots.