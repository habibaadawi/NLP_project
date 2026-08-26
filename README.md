# Hybrid Feature Architecture for Part-of-Speech (POS) Tagging

An optimized POS tagging pipeline built on the Universal Dependencies dataset, combining syntactic TF-IDF and semantic GloVe embeddings within an SVM classifier to solve the Out-of-Vocabulary (OOV) problem.

---

## 📌 Project Overview & Architecture

```
                  ┌───────────────────────────────┐
                  │   Universal Dependencies Data │
                  └──────────────┬────────────────┘
                                 │
                  ┌──────────────┴──────────────┐
                  ▼                             ▼
       [TF-IDF Vectorization]        [Pre-trained GloVe]
        (Syntax & Function Words)   (Semantic Embeddings)
                  │                             │
                  └──────────────┬──────────────┘
                                 ▼
                     [Hybrid Feature Matrix]
                                 │
                                 ▼
                       [SVM Classifier]
             (Optimized via Optuna & Tracked in MLflow)
                                 │
                                 ▼
                      [High-Performance POS Tags]

```

---

## 📊 Performance Comparison

Integrating complementary feature representations yields a substantial boost in generalization and F1-score:

<img width="414" height="297" alt="image" src="https://github.com/user-attachments/assets/31c86dec-573f-4ee9-87b5-bb9904ca73b2" />

* **7% Absolute Increase in F1-Score:** Moving from the baseline to the hybrid feature model.
* **Production Optimization:** Pruned embedding vocabulary by **17x**, shrinking the deployment footprint from **350MB down to 10MB** without sacrificing accuracy, ensuring real-time inference capability.

---

## Key Architectural Decisions

- Why Hybrid? TF-IDF captures syntax and frequent words but fails on unseen terms. Pre-trained GloVe resolves OOV issues by grouping semantically similar words via vector proximity.
- Why SVM over BERT? For high-speed POS tagging, a tuned hybrid SVM matches competitive performance while maintaining a fraction of the latency and computational cost.
---

🛠 Tech Stack & MLOps
- Modeling: Scikit-Learn (SVM), Universal Dependencies dataset.
- Features: TF-IDF (syntax) + 100D pre-trained GloVe vectors (semantics).
- Optimization & Tracking: Optuna (Bayesian hyperparameter tuning) & MLflow.
- Ops: Docker, DVC.

---

## ⚙️ Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/habibaadawi/NLP_project.git
cd NLP_project

```

### 2. Set Up Virtual Environment & Dependencies

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

```

### 3. Run Experiments & Optimization

Track hyperparameter tuning runs locally with MLflow:

```bash
python src/train.py

```
