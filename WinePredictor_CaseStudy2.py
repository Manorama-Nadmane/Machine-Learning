import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report

def CodeMarvels_Ensemble_ML():
    wine_data = pd.read_csv("WinePredictor.csv")
    
    X = wine_data.drop("Class",axis=1)
    Y = wine_data["Class"]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train , X_test , Y_train , Y_test = train_test_split(X_scaled,Y,test_size=0.3,random_state=45
                                                           ,stratify=Y)
    
    
    LOG_CLF = LogisticRegression(random_state=42,max_iter=1000) 
    SVM_CLF = SVC(probability=True,random_state=42)
    KNN_CLF = KNeighborsClassifier(n_neighbors=5)
    
    VOTING_CLF = VotingClassifier(
        estimators=[('lr',LOG_CLF),('svm',SVM_CLF),('knn',KNN_CLF)],
        voting='soft' #'soft' uses predicted values (preferred) #'hard' uses majority voting 
    )
    
    VOTING_CLF.fit(X_train,Y_train)
    
    Y_pred = VOTING_CLF.predict(X_test)
    print()
    print("Accuracy :" , accuracy_score(Y_test,Y_pred))
    print("Classification Report :" , classification_report(Y_test,Y_pred))

def main():
    print("---------- WINE PREDICTION CASE STUDY ----------")
    print("----- Wine Prediction using Ensemble Machine Learning -----")
    print("Models Used :")
    print("\t 1. Logistic Regression ")
    print("\t 2. Support Vector Machine ")
    print("\t 3. K Nearest Neighbour")
    CodeMarvels_Ensemble_ML()

if __name__ == "__main__":
    main()