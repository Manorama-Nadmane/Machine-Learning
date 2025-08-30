import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

data = pd.read_csv("WinePredictor.csv")

print(data.head())

X =data.drop("Class",axis=1)
Y = data["Class"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


kmeans = KMeans(n_clusters=3,random_state=45)
kmeans.fit(X_scaled)
predicted_labels = kmeans.labels_

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)


from sklearn.metrics import adjusted_rand_score
score = adjusted_rand_score(Y,predicted_labels)
print(f"Adjusted Rand Index ARI : {score*100:.2f} %")


plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0],X_pca[:,1],c=predicted_labels,cmap='viridis',edgecolors='k')
plt.title("K-Mean Clustering of Wine Data")
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.colorbar(label = 'Cludter Label')
plt.show()