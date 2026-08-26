# src/utils.py
import re
import nltk
from nltk.corpus import stopwords
from conllu import parse_incr #this is a function used to parse conllu data ,since it has a special format 
import numpy as np 
from sklearn.model_selection import train_test_split 
# Initialize NLTK once
nltk.download("stopwords", quiet=True)
STOP = set(stopwords.words("english"))

#---------------------------Functions for inference------------------------------

# Simple preprocessing: lowercase, remove numbers/punctuations
def preprocess_tokens_for_inference(tokens, lowercase=True):
  """
  Parameters 
  ----------
  tokens = list or str  
  lowercase = bool 

  returns 
  --------
  returns str list of processed tokens 
  """
  result = []
   
  if isinstance(tokens, str):
      tokens = tokens.split()
      pass 

  if isinstance(tokens, list):
     pass 
  
  else : 
      raise TypeError(f'Input type given is {type(tokens)} . It should be either str or list')
      
  
  for token in tokens :   
    if token is None: return None
    token = token.lower() if lowercase else token
    if is_punct_or_num(token): return None
    result.append(token)
  
  
    
  return np.array(result)

def is_punct_or_num(token):
    if token is None: return True
    if re.fullmatch(r"\d+(\.\d+)?", token): return True
    if re.fullmatch(r"\W+", token): return True
    return False



#--------------------------Functions for training-------------------------------
#Functions : load_pos_data_flat, preprocess_tokens_for_inference, is_punct_or_num 
# are all called when load_pos_data_flat is called in this sequence : 
# load_pos_data_flat()--> preprocess_tokens_for_inference() --> is_punct_or_num()
# these fucnitons are all used for inference (used by predict.py only)only not for training 
def load_conllu_data_to_flat(conllu_path, lowercase=True):
    X = []
    y = []
    with open(conllu_path, "r", encoding="utf-8") as fh:
        for tokenlist in parse_incr(fh):
            for t in tokenlist:
                if isinstance(t["id"], int):
                    word = t.get("form")
                    pos  = t.get("upostag")
                    w = preprocess_token_for_training(word, lowercase=lowercase)
                    if w is None: continue
                    X.append(w)
                    y.append(pos)
    return X, y


def load_and_split_data(data_path):
    """"
    loads conllu data and then splits it into train and test data
    Parameters
    ----------
    data_path : path to the data file 


    Returns 
    ---------
    X_train, X_test, y_train, y_test
    """

    print(f'Loading data from :{data_path}')
    X_words, y_tags = load_conllu_data_to_flat(data_path, lowercase=True)
    print('Data loaded succesfully')

    X_train, X_test, y_train, y_test = train_test_split(
      X_words, y_tags,
      test_size = 0.2, 
      random_state= 42, 
      stratify= y_tags
    )
    print("Data splitted succesfully")

    return list(X_train), list(X_test), list(y_train), list(y_test)

def preprocess_token_for_training(token, lowercase=True):
    """
    Used when loading data from CoNLL-U file .

    input : single word 
    output : preprocessed string or none
    """

    if token is None: 
        return None 
    
    if lowercase : 
        token = token.lower()
    
    if is_punct_or_num(token):
        return None 
    
    return token







#---------------------------------------------------------


## The functions below are only used for word2vec or RNNs ,but for training SVM model the above functins are enough 
def preprocess_tuples(token_tuples, lowercase=True, remove_stopwords=True, use_lemma=True):
    """
    Parameters 
    -----------
    token_tuples : expects a tuple with the base form of the word and its lemma 
    if you don't want to have the lemma you can assign use_lemma = False 
    """
    out = []
    for form, lemma, _ in token_tuples:
        # Logic: use lemma if available, else form
        t = lemma if (use_lemma and lemma and lemma != "_") else form
        if t is None: continue
        if lowercase: t = t.lower()
        if is_punct_or_num(t): continue
        if remove_stopwords and t in STOP: continue
        if len(t.strip()) == 0: continue
        out.append(t)
    return out

def read_conllu_sentences(conllu_path):
    with open(conllu_path, "r", encoding="utf-8") as fh:
        for tokenlist in parse_incr(fh):
            tokens = []
            for t in tokenlist:
                if isinstance(t["id"], int):
                    tokens.append((t.get("form"), t.get("lemma"), t.get("upostag")))
            yield tokens


  
#if __name__ == '__main__':
    #arr = preprocess_tokens_for_inference(44)
    #print(arr)
