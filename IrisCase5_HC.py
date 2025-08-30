#Hierachical Clustering 

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram , linkage

iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)


plt.figure(figsize = (10,10))
Z = linkage (X , method='ward')
dendrogram(Z,truncate_mode='lastp')
plt.title("Hierachical Clustering Dendogram")
plt.xlabel("Sample Index")
plt.ylabel("Distance")
plt.show()



hc = AgglomerativeClustering(n_clusters=3,linkage='ward')

y_hc = hc.fit_predict(X)

plt.figure(figsize = (10,10))
sns.scatterplot(x=X.iloc[:,0],y=X.iloc[:,1],hue=y_hc,
                palette="Set1")
plt.title("Hierachical Clustering on Iris Dataset")
plt.xlabel(iris.feature_names[0])
plt.ylabel(iris.feature_names[1])
plt.show()