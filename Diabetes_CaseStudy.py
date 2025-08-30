import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from warnings import simplefilter
from sklearn.metrics import accuracy_score


def plot_feature_importance(model):
    data = pd.read_csv("diabetes.csv")
    plt.figure(figsize=(15,15))
    n_features = 8
    plt.barh(range(n_features),model.feature_importances_ ,align='center')
    diabetes_features = [x for i , x in enumerate(data.columns)if i != 8]
    plt.yticks(np.arange(n_features),diabetes_features)
    plt.ylabel("Features")
    plt.xlabel("Features Importance")
    plt.ylim(-1,n_features)
    plt.savefig("Features Importance using Random forest ")
    plt.show()
      
def main():
    
    simplefilter(action='ignore',category=FutureWarning)
    print("-----Diabetes Predictor CaseStudy using random Forest-----")
    
    data = pd.read_csv("diabetes.csv")
    print("Colums in the Dataset are :",data.columns)
    print("Dimention of the Dataset are :",data.shape)
    
    X = data.loc[:,data.columns != 'Outcome']
    Y = data['Outcome']
    
    X_train, X_test, Y_train,Y_test = train_test_split(X,Y,stratify=Y,random_state=66)
    
    rf = RandomForestClassifier(n_estimators=100,random_state=0)
    rf.fit(X_train,Y_train)
    
  
    print("Accuracy of Training Dataset is :",round(rf.score(X_train,Y_train)*100,2))
    print("Accuracy of Training Dataset is :",round(rf.score(X_test,Y_test)*100,2))
    
    Y_pred = rf.predict(X_test)
    accuracy = accuracy_score(Y_test,Y_pred)
    
    print("Accuracy After Model Traning and Teasting with out Parameter Tuning :",round(accuracy*100,2))
    print("-------------------------------------------------------------------------------------------")

 
    rf = RandomForestClassifier(max_depth=11,n_estimators=100,random_state=0)
    rf.fit(X_train,Y_train)
    

    print("Accuracy of Training Dataset is :",round(rf.score(X_train,Y_train)*100,2))
    print("Accuracy of Training Dataset is :",round(rf.score(X_test,Y_test)*100,2))
    
    Y_pred = rf.predict(X_test)
    accuracy = accuracy_score(Y_test,Y_pred)
    
    print("Accuracy After Model Traning and Teasting with out Parameter Tuning :",round(accuracy*100,2))
    print("-------------------------------------------------------------------------------------------")
        
    plot_feature_importance(rf)
    
if __name__ == "__main__":
    main()