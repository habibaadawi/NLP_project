from predict import predict_sentence

def test_predict_sentence(sentence = None):
    if sentence != None :
        result = predict_sentence(sentence)
        print(f"Your test - {type(sentence)} : {result}")
    
    else : 
        # Test 1: String input
        result1 = predict_sentence("The cat sat on the mat")
        print("Test 1 - String:", result1)

        # Test 2: List input
        result2 = predict_sentence(["I", "love", "Python"])
        print("Test 2 - List:", result2)

        # Test 3: Empty input
        result3 = predict_sentence("")
        print("Test 3 - Empty:", result3)
        
        #should raise an error 
        result4 = predict_sentence(123)
        

if __name__ == "__main__":
    predictions = test_predict_sentence("i am habiba")