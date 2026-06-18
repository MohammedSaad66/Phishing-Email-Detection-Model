import argparse
import pandas as pd
import numpy as np
from src.utils import load_dataset, extract_url_features_from_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix


def build_features(texts, vectorizer=None, scaler=None, fit=True):
    # Text features
    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    if fit:
        X_text = vectorizer.fit_transform(texts)
    else:
        X_text = vectorizer.transform(texts)

    # URL / heuristic numeric features
    url_feats_df = pd.DataFrame([extract_url_features_from_text(t) for t in texts])
    if scaler is None:
        scaler = StandardScaler()
    if fit:
        X_num = scaler.fit_transform(url_feats_df)
    else:
        X_num = scaler.transform(url_feats_df)

    X = hstack([X_text, csr_matrix(X_num)])
    return X, vectorizer, scaler


def train_and_evaluate(df: pd.DataFrame):
    df = df.copy()
    df['text'] = df['text'].fillna('')
    X_texts = df['text'].values
    y = (df['label'].str.lower() == 'phishing').astype(int).values

    X_all, vectorizer, scaler = build_features(X_texts, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(X_all, y, test_size=0.2, random_state=42, stratify=y)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Safe', 'Phishing']))

    return {
        'vectorizer': vectorizer,
        'scaler': scaler,
        'model': clf,
        'accuracy': acc,
        'confusion_matrix': cm
    }


def main():
    p = argparse.ArgumentParser(description='Train phishing email detection model')
    p.add_argument('--data', default='data/sample_emails.csv', help='Path to CSV dataset')
    args = p.parse_args()

    df = load_dataset(args.data)
    result = train_and_evaluate(df)


if __name__ == '__main__':
    main()
