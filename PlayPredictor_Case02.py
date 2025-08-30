import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report


def CodeMarvelsNaiveBayes():
    # 1. Data Load 
    data = pd.read_csv("PlayPredictor.csv")
    print("Dataset Sample : \n",data.head())
    print()
    
    # 2. Encoding Catagorical features 
    le_weather =LabelEncoder()
    le_temp =LabelEncoder()
    le_play =LabelEncoder()
    
    data['Weather'] = le_weather.fit_transform(data['Weather'])
    data['Temperature'] = le_temp.fit_transform(data['Temperature'])
    data['Play'] = le_play.fit_transform(data['Play'])
    
    print("Dataset Sample Post Encoding : \n",data.head())
    print()
    # Features and Labels 
    X = data[['Weather','Temperature']]
    Y = data['Play']
    
    # 3. Split Dataset
    X_train , X_test , Y_train , Y_test = train_test_split(X,Y,test_size=0.3,random_state=42)

    # 4. Training
    naive = GaussianNB()
    naive.fit(X_train,Y_train)
    
    # 5. Prediction 
    Y_pred = naive.predict(X_test)
    
    # 6. Evaluate 
    print("Accuracy : ",accuracy_score(Y_test,Y_pred))
    print("Classification Report : \n",classification_report(Y_test,Y_pred))
    
    
    
    #Example Prediction 
    
    sample = [[2,1]]
    
    
    print("\nPrediction for Sunny and Hot : ",le_play.inverse_transform(naive.predict(sample))[0])
    
def main():
    CodeMarvelsNaiveBayes()

if __name__ == "__main__":
    main()