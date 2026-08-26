"""
compare_features.py

Compares three feature representations for POS tagging:
1. TF-IDF only (baseline)
2. Pre-trained GloVe-100 embeddings only
3. TF-IDF + GloVe combined

Run:
    python src/compare_features.py
"""

import os
import time
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import gensim.downloader as api

from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from scipy.sparse import hstack

from utils import load_and_split_data

TRAIN_DATA_PATH = "data/en_ewt-ud-train.conllu"

# Best hyperparameters found in Phase 2 (Optuna optimization)
BEST_PARAMS = {
    'C': 2.58,
    'max_iter': 3430,
    'class_weight': 'balanced'
}


def words_to_glove_features(words, glove_model, vector_size=100):
    """Convert a list of words into a GloVe embedding matrix."""
    features = []
    oov_count = 0

    for word in words:
        if word in glove_model:
            features.append(glove_model[word])
        else:
            features.append(np.zeros(vector_size))
            oov_count += 1

    coverage = (len(words) - oov_count) / len(words) * 100
    print(f"  Vocabulary coverage: {coverage:.2f}%  "
          f"(OOV: {oov_count:,}/{len(words):,})")

    return np.array(features)


def evaluate_tfidf(X_train, X_test, y_train, y_test):
    """Baseline: TF-IDF features only."""
    print("\n" + "="*60)
    print("1. TF-IDF ONLY (BASELINE)")
    print("="*60)

    start = time.time()

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LinearSVC(**BEST_PARAMS, random_state=42)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    elapsed = time.time() - start

    print(f"  Accuracy: {acc:.4f}  |  F1: {f1:.4f}  |  Time: {elapsed:.2f}s")

    return {'name': 'TF-IDF only', 'f1': f1, 'accuracy': acc,
            'time': elapsed, 'features': X_train_vec.shape[1]}, vectorizer


def evaluate_glove(X_train, X_test, y_train, y_test, glove_model):
    """GloVe embeddings only."""
    print("\n" + "="*60)
    print("2. GLOVE-100 ONLY")
    print("="*60)

    start = time.time()

    print("Converting words to GloVe vectors...")
    X_train_vec = words_to_glove_features(X_train, glove_model)
    X_test_vec = words_to_glove_features(X_test, glove_model)

    model = LinearSVC(**BEST_PARAMS, random_state=42)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    elapsed = time.time() - start

    print(f"  Accuracy: {acc:.4f}  |  F1: {f1:.4f}  |  Time: {elapsed:.2f}s")

    return {'name': 'GloVe only', 'f1': f1, 'accuracy': acc,
            'time': elapsed, 'features': X_train_vec.shape[1]}, X_train_vec, X_test_vec


def evaluate_combined(X_train_tfidf, X_test_tfidf, X_train_glove, X_test_glove,
                       y_train, y_test):
    """TF-IDF + GloVe combined."""
    print("\n" + "="*60)
    print("3. TF-IDF + GLOVE COMBINED")
    print("="*60)

    start = time.time()

    X_train_combined = hstack([X_train_tfidf, X_train_glove])
    X_test_combined = hstack([X_test_tfidf, X_test_glove])

    model = LinearSVC(**BEST_PARAMS, random_state=42)
    model.fit(X_train_combined, y_train)

    y_pred = model.predict(X_test_combined)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    elapsed = time.time() - start

    print(f"  Accuracy: {acc:.4f}  |  F1: {f1:.4f}  |  Time: {elapsed:.2f}s")

    return {'name': 'TF-IDF + GloVe', 'f1': f1, 'accuracy': acc,
            'time': elapsed, 'features': X_train_combined.shape[1]}


def save_comparison(results):
    """Save comparison table and chart to results/."""
    os.makedirs('results', exist_ok=True)

    df = pd.DataFrame(results)
    df.to_csv('results/feature_comparison.csv', index=False)

    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    print(df.to_string(index=False))

    best = df.loc[df['f1'].idxmax()]
    print(f"\n🏆 BEST: {best['name']} (F1: {best['f1']:.4f})")

    sns.set_style("whitegrid")
    plt.figure(figsize=(7, 5))
    ax = sns.barplot(
        data=df, x='name', y='f1', hue='name',
        palette=['#3498db', '#e74c3c', '#2ecc71'],
        edgecolor='black', legend=False
    )
    ax.set_ylabel('F1 Score', fontsize=12, fontweight='bold')
    ax.set_xlabel('')
    ax.set_title('Feature Representation Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim(0.70, 0.92)
    for container in ax.containers:
        ax.bar_label(container, fmt='%.4f', fontweight='bold', padding=3)
    plt.tight_layout()
    plt.savefig('results/feature_comparison.png', dpi=300, bbox_inches='tight')

    print("\n✓ Saved: results/feature_comparison.csv")
    print("✓ Saved: results/feature_comparison.png")


if __name__ == "__main__":
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║  Feature Representation Comparison                        ║
    ║  TF-IDF vs GloVe vs Combined                               ║
    ╚════════════════════════════════════════════════════════════╝
    """)

    X_train, X_test, y_train, y_test = load_and_split_data(TRAIN_DATA_PATH)

    # 1. TF-IDF baseline
    tfidf_result, vectorizer = evaluate_tfidf(X_train, X_test, y_train, y_test)
    X_train_tfidf = vectorizer.transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 2. GloVe
    print("\nLoading pre-trained GloVe-100 (first run downloads ~130MB)...")
    glove_model = api.load('glove-wiki-gigaword-100')
    glove_result, X_train_glove, X_test_glove = evaluate_glove(
        X_train, X_test, y_train, y_test, glove_model
    )

    # 3. Combined
    combined_result = evaluate_combined(
        X_train_tfidf, X_test_tfidf, X_train_glove, X_test_glove, y_train, y_test
    )

    save_comparison([tfidf_result, glove_result, combined_result])

    print("\n✓ Comparison complete!")