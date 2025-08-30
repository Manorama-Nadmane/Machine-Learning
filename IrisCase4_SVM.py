import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA

def load_filtered_iris():
    iris = load_iris()
    features = iris.data
    label = iris.target
    
    # Removing Setosa as a entity 
    features = features[label != 0]
    label = label[label != 0]
    
    return features, label
    
def plot_projection(X , Y , clf , X_support):
    
    # Reduce Features from 4d to 2d using PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    support_pca = pca.transform(X_support)

    plt.figure(figsize=(8,6))  
    for label,color , name in zip([1,2],['green','blue'],['Versicolor','Virginica']):
        plt.scatter(X_pca[Y==label,0],X_pca[Y==label,1],label=name,c=color,s=100,edgecolors='k')
    
    vec = support_pca[0]
    direction = vec/np.linalg.norm(vec)
    long_vec = direction * 5
    plt.plot([0,long_vec[0]],[0,long_vec[1]], color='red',
             linestyle = '-',linewidth =2 ,label="Support Vector" )
    
    plt.title("SVM Iris with all 4 Features (PCA Projected into 2D )")
    
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.grid(True)
    plt.show()
    
def Train_Test_Plot_SVM():
    X , Y = load_filtered_iris()
    
    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.3,random_state=40)
    
    clf = svm.SVC(kernel='linear',C=1.0)
    clf.fit(X_train,Y_train)
    
    acc = clf.score(X_test,Y_test)
    print("Accuracy of the model is : ",acc*100,"%")
    
    plot_projection(X,Y,clf,clf.support_vectors_)
    
def main():
    Train_Test_Plot_SVM()
        
if __name__ == "__main__":
    main()