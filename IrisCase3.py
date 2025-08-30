from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

def MarvellousKNeighborsClassifier(plot=False,extra_plot=False):

    Dataset = load_iris()
    Data = Dataset.data
    Target = Dataset.target 
#   use only first 2 features for plotting
    Data_2D = Data[:, :2]
    
    Data_train, Data_test, Target_train, Target_test= train_test_split(Data_2D,Target,test_size=0.5, random_state=42)

    Classifier = KNeighborsClassifier(n_neighbors=5)
    Classifier.fit(Data_train, Target_train)

    Predicitoin = Classifier.predict(Data_test)
    Accuracy = accuracy_score(Target_test, Predicitoin)
    if plot:
        plot_decision_boundary(Classifier, Data_2D,Target)
    if extra_plot:
        plot_accuracy_vs_k(Data_test, Data_test, Target_train, Target_test)
    return Accuracy

def plot_decision_boundary(model, X,y):
    h = 0.02
    x_min, x_max = X[:, 0].min()-1, X[:, 0].max() + 1    
    y_min, y_max = X[:, 0].min()-1, X[:, 1].max() + 1    
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = model.predict(np.c_[xx.ravel(),yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(10,6))
    plt.contourf(xx, yy, Z, cmap=plt.cm.Pastel1)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=plt.cm.Set1)
    plt.xlabel('Features 1(e.g. Sepal length)')
    plt.ylabel('Feature 2 (e.g. Sepal width)')
    plt.title('KNN Decision Boundaries (k=5)')
    plt.grid(True)
    plt.show

def plot_accuracy_vs_k(X_train, X_test, y_train, y_test):
    neighbors = range(1, 21)
    accuracies = []  
    for k in neighbors:
        clf = KNeighborsClassifier(n_neighbors=k)
        clf.fit(X_train, y_train) 
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        accuracies.append(acc) 

    plt.figure(figsize=(10,6))
    plt.plot(neighbors, accuracies, marker='o', linestyle='-', color='blue')
    plt.title('Accuracy vs. Number of Neighnors (k)')
    plt.xlabel('Numbers of Neighbors (k)')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.xticks(neighbors)
    plt.show()      

def main():
    Ret = MarvellousKNeighborsClassifier(plot= True, extra_plot=True)
    print("Accuracy of Iris Dataset with KNN is ", Ret *100)

if __name__ == "_main_":
    main()
 