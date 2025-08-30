import math
import numpy as np
import pandas as pd
from seaborn import countplot
import matplotlib.pyplot as plt
from matplotlib.pyplot import figure,show
from sklearn.metrics import accuracy_score , confusion_matrix , classification_report
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

def Plotting_Analysis():
    titanic_data = pd.read_csv("titanic.csv")
    
    print("Visualization : Survived or Non Survived Passangers")
    
    figure()
    target = "Survived"
    
    countplot(data = titanic_data , x = target).set_title("Survived or Non Survived ")
    plt.savefig("1.png",dpi = 300 , bbox_inches = 'tight')
    show()

    print("Visualization : Survival Classification based on Gender")
    countplot(data = titanic_data , x = target , hue="Sex").set_title("Survived Classification based on Gender ")
    plt.savefig("2.png",dpi = 300 , bbox_inches = 'tight')
    show()
    
    print("Visualization : Survival Classification based on Passanger Class")
    countplot(data = titanic_data , x = target , hue="Pclass").set_title("Survived Classification based on Passanger Class ")
    plt.savefig("3.png",dpi = 300  ,bbox_inches = 'tight')
    show()
    
    print("Visualization : Survival Classification based on Passanger Age")
    figure()
    titanic_data["Age"].plot.hist().set_title("Survival Classification based on Passanger Age")
    plt.savefig("4.png",dpi = 300  ,bbox_inches = 'tight')
    show()
    
    print("Visualization : Survival Classification based on Passanger Fare")
    figure()
    titanic_data["Fare"].plot.hist().set_title("Survival Classification based on Passanger Fare")
    plt.savefig("5.png",dpi = 300  ,bbox_inches = 'tight')
    show()
    
def codemarvelsTitanicLogistic():
    titanic_data = pd.read_csv("titanic.csv")
    print("First 5 Entries from loaded dataset : ")
    print(titanic_data.head())
    print()
    print("Number of Passangers are")
    print(len(titanic_data))
    print()
    
    # Handle missing values
    titanic_data["Age"].fillna(titanic_data["Age"].median(), inplace=True)
    titanic_data["Fare"].fillna(titanic_data["Fare"].median(), inplace=True)
    titanic_data["Embarked"].fillna(titanic_data["Embarked"].mode()[0], inplace=True)
    
    # Convert categorical to numeric
    titanic_data["Sex"] = titanic_data["Sex"].map({"male": 0, "female": 1})
    titanic_data["Embarked"] = titanic_data["Embarked"].map({"S": 0, "C": 1, "Q": 2})
    
    # Feature selection
    X = titanic_data.drop(["Survived", "Name", "Ticket", "Cabin"], axis=1)
    Y = titanic_data["Survived"]
    
    
    X_train , X_test , Y_train , Y_test = train_test_split(X,Y,test_size=0.4)
    
    log_model = LogisticRegression()
    
    log_model.fit(X_train,Y_train)

    prediction = log_model.predict(X_test)
    
    
    print("Classification Report of Logistic Regression is : ")
    print(classification_report(Y_test,prediction))
    print()
    
    print("Confusion Matrix of Logistic Regression is : ")
    print(confusion_matrix(Y_test,prediction))
    print()
    
    print("Accuracy of Logistic Regression is : ")
    print(accuracy_score(Y_test,prediction))
def main():
    print("---------- TITANIC PREDICTION ----------")
    print()
    print("Logistic Regression of Titanic Dataset")
    codemarvelsTitanicLogistic()
    Plotting_Analysis()
    
    
if __name__ == "__main__":
    main()