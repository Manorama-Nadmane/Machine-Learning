from sklearn import tree
import time 


def BallPrediction(weight, surface):
    #Features 
    # Rough = 1 
    # Smooth = 0 
    features = [[35,1],[47,1],[90,0],[48,1],
                [92,0],[36,1],[93,0],[35,1],
                [35,1],[35,1],[96,0],[43,1],
                [110,0],[38,1],[99,0],[103,0]]


    # labels
    # Tennis = 2 
    # Cricket = 3
    labels = [2,2,3,2,
            3,2,3,2,
            2,2,3,2,
            3,2,3,3]
    
    # Decision Tree Model Training 
    obj = tree.DecisionTreeClassifier()
    
    obj = obj.fit(features,labels)
    
    ball = obj.predict([[weight,surface]])
    
    print(ball)
    
    return ball

    
    
def main():
    print("----- Ball Case Study Using Decision Tree -----")
    
    print("Please Enter the weight of ball to predict in gms: ")
    
    weight = int(input())
    
    print("Please Describe Surface of the ball Rough/Smooth")
    
    surface = input()
    
    if surface.lower() == "rough":
        surface = 1
    elif surface.lower() == "smooth":
        surface = 0
    else:
        print("Invalid Surface !!!")
        exit()
    
    # Tennis = 2 
    # Cricket = 3
    
    ball = BallPrediction(weight,surface)
    if ball == 2 :
        print("Ball Seems like a Tennis Ball !!!")
    elif ball == 3 :
        print("Ball Seems like a Cricket Ball !!!")
        
if __name__ == "__main__":
    start_time = time.time()
    main()
    end_time = time.time()
    
    print("Total Time Required is : ",end_time - start_time)