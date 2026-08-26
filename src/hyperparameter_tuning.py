import optuna
import mlflow
import mlflow.sklearn
import joblib
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import os
from pathlib import Path
from utils import load_and_split_data, load_conllu_data_to_flat

import sys 
sys.path.insert(0, 'src')

TRAIN_DATA_PATH = "data/en_ewt-ud-train.conllu"
EXPERIMENT_NAME = "pos_tagging_optimization"

def optimize_svm(X_train, X_test, y_train, y_test, n_trials=30):
    """
    optimize SVM hyoerparametrs using optuna 

    Args : 
       X_train, X_test, y_train, y_test : training and test data 
       n_trials : number of optimization trials 

    returns : 
      study : Optuna study object with results 
    """

    print('\n' + '='*60)
    print("OPTIMIZING SVM HYPERPARAMETERS")
    print('\n' + '='*60)

    mlflow.set_experiment(experiment_name=EXPERIMENT_NAME)

    def objective(trial):
        """Objective funciton for Optuna to optimize"""
    
        params = {
            'C' : trial.suggest_float('C', 0.01, 100.0, log=True),
            'max_iter' : trial.suggest_int('max_iter', 1000, 5000),
            'class_weight' : trial.suggest_categorical('class_weight', [None, 'balanced'])
        }

        with mlflow.start_run(run_name=f'SVM_trial_{trial.number}'):
            
            vectorizer = TfidfVectorizer(
                max_features=5000, 
                ngram_range =(1,2),
                analyzer='word'
            )

            X_train_vec = vectorizer.fit_transform(X_train)
            X_test_vec = vectorizer.transform(X_test)

            model = LinearSVC(**params, random_state=42)
            model.fit(X_train_vec, y_train)

            y_pred = model.predict(X_test_vec)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average = 'weighted')


            mlflow.log_params(params)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_accuracy", f1)
            mlflow.log_metric("trial_number", trial.number)
            mlflow.set_tag("model_type", "SVM")

            print(f"Trial {trial.number:3d} | F1 : {f1:4f} | Accuracy : {accuracy:4f} | C={params['C']:.4f} ")
            
            if trial.number ==0 or f1 > study.best_value: 
                best_vectorizer = vectorizer

            
            return f1
    
    study = optuna.create_study(
        direction='maximize',
        study_name = 'svm_optimization'
    )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True )

    print('\n' + '='*60)
    print("OPTIMIZING COMPLETE !")
    print('\n' + '='*60)

    print(f"Best F1 Score: {study.best_value:.4f}")
    print(f"Best Paramters: {study.best_params}")

    return study 

def save_best_model(X_train, X_test, y_train, y_test, study = None, best_params = None):
    """Train and save the best modek from optimization"""

    print('/n' + "="*60)
    print ("TRAINING AND SAVING THE BEST MODEL")
    print('='*60)

    if study != None and best_params == None : 
     best_params = study.best_params 
    elif best_params != None : 
        pass 

    print(f'Using parameters:{best_params}')

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        analyzer='word'
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LinearSVC(**best_params, random_state=42)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f'Final Model Performance:')
    print(f'Accuracy: {accuracy}')
    print(f'F1 Score : {f1}')

    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/svm_model_best.pkl')
    joblib.dump(vectorizer, 'models/vectorizer_best.pkl')

    print(f'Model Saved : models/svm_model_best.pkl')
    print(f'Vectorizer Saved : models/vectorizer_best.pkl')
    
    return model, vectorizer

def load_best_model_from_mlflow(experiment_name = EXPERIMENT_NAME):
    """
    load the best model configuration from MLflow without re-running optimization 

    Returns 
    --------
    best_params : dict of best parameters 
    best_metrics : dict of best metrics 

    """
    print('='*60)
    print('Loading best model from MLflow')
    print('='*60)

    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None : 
        raise ValueError(f'Expermiment {experiment_name} not found' )
    
    # get all the runs from this experiment 
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=['metrics.f1_score DESC'],
        max_results=1 #get only the best one 

    )

    if not runs: 
        raise ValueError(f'No runs found in ')
    
    best_run = runs[0]

    best_params = best_run.data.params
    best_metrics = best_run.data.metrics

    print(f"\n✓ Found best model:")
    print(f"  Run ID: {best_run.info.run_id}")
    print(f"  F1 Score: {best_metrics.get('f1_score', 0):.4f}")
    print(f"  Accuracy: {best_metrics.get('accuracy', 0):.4f}")
    print(f"\n  Parameters:")
    for key, value in best_params.items():
        print(f"    {key}: {value}")

    processed_params = {
        'C' : float(best_params['C']),
        'max_iter' : int(best_params['max_iter']),
        'class_weight' : None if best_params['class_weight'] == 'None' else best_params['class_weight']
    }

    return processed_params, best_metrics

if __name__ == "__main__":
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║  POS Tagger Hyperparameter Optimization                   ║
    ║  MLflow + Optuna Integration                              ║
    ╚════════════════════════════════════════════════════════════╝
    """)

    X_train, X_test, y_train, y_test = load_and_split_data(TRAIN_DATA_PATH)

    #study = optimize_svm(X_train, X_test, y_train, y_test, n_trials=10) --> run this code ,if you didn't optimize the model yet, otherwise (if the experiment already exists in mlflow ) run load_best_model_from_mlflow() fucntion
    print("\n" + "="*60)
    print("LOAIDNG BEST PARAMETERS FROM MLFLOW...")
    print("="*60)
    #the EXPERIMENT_NAME already exists in MLflow ,so I will get it from mlflow directly uisng load_best_model_from_mlflow() 
    best_params, best_metrics = load_best_model_from_mlflow(EXPERIMENT_NAME)
    

    best_model, best_vectorizer = save_best_model(X_train, X_test, y_train, y_test, best_params=best_params)
    
    print("\n" + "="*60)
    print("SAVING THE BEST MOEDL AND VECTORIZER")
    print("="*60)
    joblib.dump(best_model, 'models/svm_best_model.pkl')
    joblib.dump(best_vectorizer, 'models/svm_vectorizer.pkl')

    print("\n" + "="*60)
    print("✓ OPTIMIZATION COMPLETE!")
    print("="*60)
    print(f"Best Parameters: {best_params}")
    print("\n📊 View results: mlflow ui")
    print("📁 Model saved: models/svm_model.pkl")