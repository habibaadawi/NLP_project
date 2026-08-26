import os
import joblib
import numpy as np
from utils import  preprocess_tokens_for_inference, is_punct_or_num

MODEL_PATH = "models/svm_model.pkl"
VEC_PATH = "models/vectorizer.pkl"

def predict_sentence(raw_sentence):
    
    #Input Validation 
    if not isinstance(raw_sentence, (str, list)):
        raise TypeError(f"Expected str or list, got {type(raw_sentence)}")

    if not raw_sentence : 
        raise ValueError("Empty input provided")
    
    #convert the raw sentence to a list of tokens 
    if isinstance(raw_sentence, str):
        tokens = raw_sentence.split()
    else : 
        tokens = raw_sentence
    

    if not os.path.exists(MODEL_PATH) or not os.path.exists(VEC_PATH):
        return f"Error: Files not found at {MODEL_PATH} or {VEC_PATH}"
    
    #preprocessing the tokens
    cleaned_words = preprocess_tokens_for_inference(tokens)

    #upload the model and the vectorizer 
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)
    
    #transform the input
    X = vectorizer.transform(cleaned_words)
    
    #predict the input 
    predicitons = model.predict(X)

    return list(zip(cleaned_words.tolist(), predicitons.tolist()))



if __name__ == "__main__":
    ls = predict_sentence('i am habob')
    print(ls)