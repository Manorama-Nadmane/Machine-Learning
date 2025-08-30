import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error , r2_score



def load_data(filepath):
    return pd.read_csv(filepath)


def preprocess_data(data):
    X = data.iloc[:,0].values.reshape(-1,1) # HeadSize
    Y = data.iloc[:,1].values.reshape(-1,1) # BrainWeight
    
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    
    X_Scaled = scaler_X.fit_transform(X)
    Y_Scaled = scaler_Y.fit_transform(Y)
    
    return X_Scaled, Y_Scaled, scaler_X, scaler_Y


def train_model(X_train, Y_train):
    model = SVR(kernel='rbf')
    model.fit(X_train,Y_train.ravel())
    return model


def evalute_model(model, X_test, Y_test, scaler_Y):
    prediction_scaled = model.predict(X_test)
    predictions = scaler_Y.inverse_transform(prediction_scaled.reshape(-1,1))
    
    actual = scaler_Y.inverse_transform(Y_test)
    
    mse = mean_squared_error(actual,predictions)
    r2 = r2_score(actual,predictions)
    
    print("Mean Squre Error : ",mse)
    print("R^2 Score :",r2)
    
    return predictions, actual


def plot_prediction(X_test, Y_test, Y_pred):
    plt.scatter(X_test,Y_test,color='blue', label='Actual')
    plt.scatter(X_test,Y_test,color='red', label='Predicted', marker='x')
    plt.title("Head Size Vs Brain Weight - SVM Registration")
    plt.xlabel("Head Size (cms)")
    plt.ylabel("Brain Weight ()")
    plt.legend()
    plt.grid(True)
    plt.show()



def main():
    file_path = "headbrain.csv"
    data = load_data(file_path)
    
    X_Scaled, Y_Scaled, scaler_X, scaler_Y = preprocess_data(data)
    X_train, X_test, Y_train, Y_test = train_test_split(X_Scaled,Y_Scaled,test_size=0.2, random_state=42)
    
    model = train_model(X_train, Y_train)
    Y_prep, Y_Actual =evalute_model(model,X_test,Y_test,scaler_Y)
    
    X_test_original = scaler_X.inverse_transform(X_test)
    plot_prediction(X_test_original,Y_Actual,Y_prep)
    
    
if __name__ =="__main__":
    main()