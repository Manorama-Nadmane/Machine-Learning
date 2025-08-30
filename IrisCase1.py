from sklearn.datasets import load_iris
import numpy as np
from sklearn import tree

iris = load_iris()


print("FEATURES IN IRIS DATASET")
print(iris.feature_names)


print("LABELS IN IRIS DATASET")
print(iris.target_names)

test_index = [110,75,49,83,15,35]
training_labels = np.delete(iris.target,test_index)
training_features = np.delete(iris.data,test_index,axis=0)

test_labels = iris.target[test_index]
test_features = iris.data[test_index]

classifier = tree.DecisionTreeClassifier()

classifier.fit(training_features,training_labels)

print("VALUES THAT WE REMOVED FROM TESTING")
print(test_labels)

print("RESULT OF TESTING")
print(classifier.predict(test_features))