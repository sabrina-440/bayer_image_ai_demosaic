##########################################################################
# Creating Linear Regression Model to Convert Bayer RAW images to RGB
# using Trainning data 
#
#Author: Sabrina Punjani, 2023
#ref https://www.kaggle.com/code/jaypradipshah/multiple-linear-regression-from-scratch
#
##########################################################################

#import libraries
import numpy as np
import cv2
from array import *



rgbval = {
    'r':(1, 0, 0),
    'g':(0, 1, 0),
    'b':(0,0,1) 
}

# read the input image
bayer_img = cv2.imread('rggbphoto.jpg')
gt_img = cv2.imread('photos/photo.jpg')
height, width, ch = bayer_img.shape



#get pixel dimentions
width=bayer_img.shape[1]
height=bayer_img.shape[0]
reconstructed_img =bayer_img

Xred = [[0]*width]*height  #bayer_img
Yred = [[0]*width]*height #gt_img
X = [[0,0,0]*width]*height
Y = X = [[0,0,0]*width]*height
#fill in red patches (rggb model)
for i in range(height-2):
    for j in range(height-2):
        
        if i%2 == 0:
            if i%2 ==0: #red
                reconstructed_img[i][j] = bayer_img[i][j]#*rgbval['r']
            else: #green
                reconstructed_img[i][j] = ('0','0','0')#bayer_img[i][j]#*rgbval['g']
        else:
            if i%2 ==0: #green
                reconstructed_img[i][j] =  ('0','0','0')#bayer_img[i][j]#*rgbval['g']
            else: #blue
                reconstructed_img[i][j] =  ('0','0','0')#bayer_img[i][j]#*rgbval['b']
        
        Xred[i][j]= int(bayer_img[i][j][0])
        Yred[i][j] = int(gt_img[i][j][0])
        X[i][j][0]=int(bayer_img[i][j][0])
        X[i][j][1]=int(bayer_img[i][j][1])
        X[i][j][2]=int(bayer_img[i][j][2])
        Y[i][j][0]=int(gt_img[i][j][0])
        Y[i][j][1]=int(gt_img[i][j][1])
        Y[i][j][2]=int(gt_img[i][j][2])

    
#cv2.imshow("patched", reconstructed_img)#reconstructed_img)
# #initialize parameters
# x_max, y_max, ch = img.shape
# x_i = ([0]*x_max)*y_max





cv2.waitKey(0)
cv2.destroyAllWindows()

# for i in bayer_img:
#     print(i)
#X= [array('i', i) for i in bayer_img]  # bayer_img
#print(X)

####################### Linear Regression ############################
#modedl y=a0 + a1x1 +a2x2 +a3x3
#define x1 as Red, x2 as Green, x3 as Blue
class MultipleLinearRegression():

  def __init__(self):
    pass

  def forward(self,X,y,W):
    """
    Parameters:
    X (array) : Independent Features
    y (array) : Dependent Features/ Target Variable
    W (array) : Weights 

    Returns:
    loss (float) : Calculated Sqaured Error Loss for y and y_pred
    y_pred (array) : Predicted Target Variable
    """
    y_pred=0
    for n in range(len(W)):
        y_pred += W[n]*X[n]
    #y_pred = [sum(np.dot(W ,X))]
    MSE = ((y_pred-y)**2)/2   #Mean Squared Error #Loss = Squared Error, we introduce 1/2 for ease in the calculation
    return MSE, y_pred

  def updateWeights(self,X,y_pred,y_true,W,alpha,index):
    """
    Parameters:
    X (array) : Independent Features
    y_pred (array) : Predicted Target Variable
    y_true (array) : Dependent Features/ Target Variable
    W (array) : Weights
    alpha (float) : learning rate
    index (int) : Index to fetch the corresponding values of W, X and y 

    Returns:
    W (array) : Update Values of Weight
    """
    for i in range(len(X[1])):#X.shape[1]):
      #alpha = learning rate, rest of the RHS is derivative of loss function
      print((alpha * (y_pred-y_true[index][i])*X[index][i]) )
      
      W[i] -= (alpha * (y_pred-y_true[index][i])*X[index][i]) 
    return W

  def train(self, X, y, epochs=1, alpha=0.001, random_state=0):
    """
    Parameters:
    X (array) : Independent Feature
    y (array) : Dependent Features/ Target Variable
    epochs (int) : Number of epochs for training, default value is 10
    alpha (float) : learning rate, default value is 0.001

    Returns:
    y_pred (array) : Predicted Target Variable
    loss (float) : Calculated Sqaured Error Loss for y and y_pred
    """

    num_rows =X.shape[0] #Number of Rows
    num_cols =X.shape[1] #Number of Columns 
    W = np.random.randn(1,num_cols) / np.sqrt(num_rows) #Weight Initialization

    #Calculating Loss and Updating Weights
    train_loss = []
    num_epochs = []
    train_indices = [i for i in range(X.shape[0])]
    for j in range(epochs):
      cost=0
      np.random.seed(random_state)
      np.random.shuffle(train_indices)
      for i in train_indices:
        loss, y_pred = self.forward(X[i],y[i],W[0])
        cost+=loss
        W[0] = self.updateWeights(X,y_pred,y,W[0],alpha,i)
      train_loss.append(cost)
      num_epochs.append(j)
    return W[0], train_loss, num_epochs

  def test(self, X_test, y_test, W_trained):
    """
    Parameters:
    X_test (array) : Independent Features from the Test Set
    y_test (array) : Dependent Features/ Target Variable from the Test Set
    W_trained (array) : Trained Weights
    test_indices (list) : Index to fetch the corresponding values of W_trained,
                          X_test and y_test 

    Returns:
    test_pred (list) : Predicted Target Variable
    test_loss (list) : Calculated Sqaured Error Loss for y and y_pred
    """
    test_pred = []
    test_loss = []
    test_indices = [i for i in range(X_test.shape[0])]
    for i in test_indices:
        loss, y_test_pred = self.forward(X_test[i], W_trained, y_test[i])
        test_pred.append(y_test_pred)
        test_loss.append(loss)
    return test_pred, test_loss
    

  def predict(self, W_trained, X_sample):
    prediction = sum(np.dot(W_trained * X_sample))
    return prediction



regressor = MultipleLinearRegression()
W_trained, train_loss, num_epochs = regressor.train(X, Y, epochs=200, alpha=0.0001)

print(W_trained)
##### define cost function #####
'''def error(yi_measured, yi_model): #Sr
    for n in range(yi_model):
        Sr+=((yi_measured[n]-yi_model[n])**2) 
    return Sr
#https://www.kaggle.com/code/jaypradipshah/multiple-linear-regression-from-scratch
array1 = np.array([n, sum(x1i) , sum(x2i)],[])
array3 = np.array([sum(yi)], [x1i*yi])'''

