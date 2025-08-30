import pandas as pd # type: ignore
from sklearn import tree # type: ignore
from sklearn.preprocessing import LabelEncoder # type: ignore
import time 
import matplotlib.pyplot as plt 

def BallPlot(file_path):
    df = pd.read_excel(file_path)
    
    sport_counts = df['Sport'].value_counts()
    
    plt.figure(figsize=(8,5)) # type: ignore
    sport_counts.plot(kind='bar',color='skyblue',edgecolor = 'black')
    
    plt.title('Count of each Sport ')
    plt.xlabel('Sport')
    plt.ylabel('Count')
    plt.grid(axis='y',linestyle='--',alpha = 0.8)
    plt.show()


def BallPredictor(weight,surface):
    file_path = "BallCase.xlsx"
    
    df = pd.read_excel(file_path)
    
    surface_encoder = LabelEncoder()
    sports_encoder = LabelEncoder()
    
    df['Surface'] = surface_encoder.fit_transform(df['Surface'])
    df['Sport'] = sports_encoder.fit_transform(df['Sport'])
    
    
    features = df[['Weight','Surface']]
    lable = df['Sport']
    
    model = tree.DecisionTreeClassifier()

    
    model.fit(features,lable)
        
    test_surface_encoded = surface_encoder.transform([surface])[0]
    
    prediction = model.predict([[weight,test_surface_encoded]])
    
    predicted_lable = sports_encoder.inverse_transform(prediction)
    
    print(f"Prediction: Your object seems like {predicted_lable[0]} Ball...")
    BallPlot(file_path)




def main():
    print("------------ball case Study using Decision Tree -----------")
    
    print("Please Enter the weight of ball to predict in gms: ")
    
    weight = int(input())
    
    print("Please Describe surface of thr ball Rough/Smooth ")
    
    surface = input().capitalize()
    
    BallPredictor(weight , surface )
        

    
if __name__ == "_main_":
    start_time = time.time()
    main()
    end_time = time.time()
    print("Total Time Requirment is ", end_time - start_time)
    
    