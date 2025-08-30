import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error , r2_score

def Plot_Graph(X,Y,Y_test , Y_pred):
    plt.scatter(Y_test,Y_pred,color="blue",alpha=0.5)
    plt.xlabel("Actual Housing Values")
    plt.ylabel("Predicted Housing Values")
    plt.title("Linear Regression - California Housing Prices")
    plt.plot([Y.min(),Y.max()],[Y.min(),Y.max()],'r--') # Perfect Fit Line
    
    plt.show()

def CodeMarvelsLinearRegression():
    housing = fetch_california_housing()
    
    X = housing.data
    Y = housing.target
    
    print("Features : \n",housing.feature_names)
    print("Row Count : ",len(housing.data))
    
    hsg_data = pd.DataFrame(housing.data)
    print("Data Sample : \n",hsg_data.head())

    X_train , X_test ,Y_train , Y_test = train_test_split(X,Y,test_size=0.3,random_state=42)
    
    linear = LinearRegression()
    
    linear.fit(X_train,Y_train)
    
    Y_pred = linear.predict(X_test)
    
    print("MSE : \n",mean_squared_error(Y_test,Y_pred))
    print("R2 Score : \n",r2_score(Y_test,Y_pred))
    
    print("Sample Input : ")
    sample_input = np.array([[5.0000,25.0,6.0,2.8,400.0,2.03,37.38,-122.15]])
    predicted_Value = linear.predict(sample_input)
    
    print("Predicted Housing Price : $",predicted_Value[0]*100000 )
    print("Predicted Housing Price : Rs",predicted_Value[0]*100000*83 )
    
    print("Graph Plot : ")
    Plot_Graph(X,Y,Y_test , Y_pred)

def main():
    CodeMarvelsLinearRegression()
    
    
if __name__ == "__main__":
    main()