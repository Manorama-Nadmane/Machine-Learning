from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

def CodeMarvels_KNeighborsClassifier():
    
    
    
    dataset = load_iris()
    features = dataset.data
    label = dataset.target
    
    
    Data_train, Data_test, Target_train, Target_test = train_test_split(features,label,test_size=0.5)
    
    knn_classifier = KNeighborsClassifier()
    
    knn_classifier.fit(Data_train,Target_train)
    
    predictions = knn_classifier.predict(Data_test)
    
    Accuracy = accuracy_score(Target_test,predictions)
    
    print("Accurancy of the model is :", Accuracy*100 , "%")

def main():
    CodeMarvels_KNeighborsClassifier()


if __name__ == "__main__":
    main()
 