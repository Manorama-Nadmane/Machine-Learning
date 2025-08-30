import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from warnings import simplefilter

def plot_important_features(model, feature_names):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(12,6))
    plt.title("Feature Importances - Random Forest")
    plt.bar(range(len(importances)), importances[indices], align="center")
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=90)
    plt.tight_layout()
    plt.show()

def main():
    simplefilter(action='ignore', category=FutureWarning)
    print("----- Breast Cancer Case Study using Random Forest -----")

    bc = load_breast_cancer()
    X = bc.data
    Y = bc.target
    feature_names = bc.feature_names

  
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=42)

    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train, Y_train)

    predictions = rf.predict(X_test)
    accuracy = accuracy_score(Y_test, predictions)
    print(f"Accuracy: {accuracy:.4f}")

    plot_important_features(rf, feature_names)

if __name__ == "__main__":
    main()
