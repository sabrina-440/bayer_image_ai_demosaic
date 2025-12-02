import numpy as np
import cv2
import math
from numpy.linalg import inv

# read the input image
bayer_img = cv2.imread('rggbphoto.jpg')
gt_img = cv2.imread('photos/photo.jpg')
height, width, ch = bayer_img.shape

#neighbours 
window_size = 5
shrink= window_size//2

#get pixel dimentions
width=bayer_img.shape[1]
height=bayer_img.shape[0]
reconstructed_img =bayer_img

Xred = [[0]*width]*height  #bayer_img
Yred = [[0,0,0,0]*width]*height #gt_img

X1 = np.array([[0]*(width)]*height)#data has 2 dimensions: color1 , color2 
X2 = np.array([[0]*(width)]*height)
Y = np.array([[0]*width]*height) #ground truth values

#fill in red patches (rggb model)

for i in range(height):
    for j in range(width):
        
        if i%2 == 0:
            if j%2 ==0: #red
                #reconstructed_img[i][j] = bayer_img[i][j]
                X1[i][j] =  bayer_img[i][j][1] #color1 green
                X2[i][j] =  bayer_img[i][j][2]  # color2 blue
                Y[i][j] = gt_img[i][j][0]
            else: #green
                #reconstructed_img[i][j] = ('0','0','0')
                X1[i][j] =  bayer_img[i][j][0]  #color1 red 
                X2[i][j] =  bayer_img[i][j][2]  #color2 blue
                Y[i][j] = gt_img[i][j][1]
                
        else:
            if j%2 ==0: #green
                #reconstructed_img[i][j] =  ('0','0','0')
                X1[i][j] =  bayer_img[i][j][0]  #color1 red 
                X2[i][j] =  bayer_img[i][j][2]  #color2 blue
                Y[i][j] = gt_img[i][j][1]
            else: #blue
                #reconstructed_img[i][j] =  ('0','0','0')
                X1[i][j] =  bayer_img[i][j][1]  #color1 green
                X2[i][j] =  bayer_img[i][j][0]  # color2 red
                Y[i][j] = gt_img[i][j][2]



A = np.array([[0]*width]*height)


      

m = window_size**2
n= width*height

Z = [[0]*m]*n

#model y= a0Z0 + a1Z1 + ... + amZm
def demosaic(a, x):
    """ A method that runs our linear model
    w : np.ndarray (1, num_dimensions)
        A weight matrix which will be fit to the data
    b : float (1, 1)
        The bias unit for our linear model
    x : np.ndarray (num_dimensions, num_examples)
        The m input examples for which we would like to predict a y value
    """
    return (a @ x )

m, n = X1.shape
##### define cost function #####
def cost(x,y, theta):
    return ((np.matmul(x, theta)-y).T@(np.matmul(x, theta)-y))/(2*y.shape[0])   


def Sr(yi_measured, yi_model): 
    Sr=0
    
    for i in range(len(yi_model)):
        for j in range(len(yi_model[0])):
            Sr+=((yi_measured[i][j]-yi_model[i][j])**2) 
    return Sr#(math.sqrt(RMSE))


def initialize_parameters(m, n):
    """
    n : int
        The dimensions of the data
    """
    return np.zeros((m, n)), 0

def solve_for_a(x,y,A):
    pass
def gradient(x, y, y_pred):
    """
    x : np.ndarray (num_dimensions, num_examples)
        The m input examples for which we would like to predict a y value
    y : np.ndarray (num_examples, 1)
        The ground truth results
    y_pred : np.ndarray (num_examples, 1)
        Our model's predictions
    """
    dw = ((y_pred - y) * x).mean()
    db = (y_pred - y).mean()
    return dw, db
# m denotes the number of examples here, not the number of features
def gradient_descent(x, y, theta, alpha, m, numIterations):
    neighbors = 25
    xTrans = x.transpose()
    for i in range(0, numIterations):
        hypothesis = x @ theta
        loss = hypothesis - y
        # avg cost per example (the 2 in 2*m doesn't really matter here.
        # But to be consistent with the gradient, I include it)
        cost = np.sum(loss ** 2) / (2 * m)
        print("Iteration %d | Cost: %f" % (i, cost))
        # avg gradient per example
        gradient = (xTrans @ loss) / m
        # update
        
        theta = theta - alpha * gradient
    return theta
def minimize_Sr(y, x):
    global m, n
    A = (inv(Z.transpose() @ Z) @ Z.transpose()) @ Y
    return A

def old_gradient_descent(x, y, w, b, epochs=10, learning_rate=1):#0.0025):
    """
    x : np.ndarray (num_dimensions, num_examples)
        The m input examples for which we would like to predict a y value
    y : np.ndarray (num_examples, 1)
        The ground truth results
    w : np.ndarray (1, num_dimensions)
        A weight matrix which will be fit to the data
    b : float
        The bias unit for our linear model
    epochs : int
        The number of times our model iterates over the entire training set
    learning_rate : float
        The rate at which our model tends to adjust it's parameters
    """
    for i in range(epochs):
        # predict the value of y with our current model
        y_pred = demosaic(w, b, x)
        
        # compute the gradient with respect to w and b
        dw, db = gradient(x, y, y_pred)
        
        # adjust w and b as to minimize the cost function
        w -= learning_rate * dw
        b -= learning_rate * db
        
    return w, b

def solve(x, y):
    """
    x : np.ndarry (num_dimensions, num_examples)
        The m input examples for which we would like to predict a y value
    y : np.ndarray (num_examples, 1)
        The ground truth results 
    """
    
    # extract the shape of x
    m, n = x.shape
    
    # concatenate a row of ones with our training data
    x = np.concatenate((np.ones((1, n)), x), axis=0)
    
    # plug in x and y to the normal equation
    a = np.linalg.inv((x @ x.T)) @ (x @ y.T)
    
    # extract the w and b values from the calculation
    a, b = a[1:,].reshape(1, m), float(a[0,])
    
    return a, b

def cof_max(x,y, A):
    
    A = np.divide(y,x)
    return A

def model(x1,x2, y, epochs=100, learning_rate=0.0025):
    global reconstructed_img
    
    #for X1
    for i in range(shrink, len(x1)-shrink):
        for j in range(shrink, len(x1[0])):
            xi = x1[i-shrink:i+shrink][j-shrink:j+shrink]
            # solve for a and b
            ai ,b= solve(xi, y)
            if i%2==0:
                if j%2 ==0:
                    reconstructed_img[i][j][1] = np.inner(ai,xi)
                else:
                    reconstructed_img[i][j][0] = np.inner(ai,xi)
            else:
                if j%2==0:
                    reconstructed_img[i][j][0] = np.inner(ai,xi)
                else:
                    reconstructed_img[i][j][1] = np.inner(ai,xi)
    #for X2
    for i in range(shrink, len(x2)-shrink):
        for j in range(shrink, len(x2[0])):
            xi = x2[i-shrink:i+shrink][j-shrink:j+shrink]
            # solve for a and b
            ai ,b= solve(xi, y)
            if i%2==0:
                if j%2 ==0:
                    reconstructed_img[i][j][2] = np.inner(ai,xi)
            else:
                if j%2==0:
                    reconstructed_img[i][j][2] = np.inner(ai,xi)
                else:
                    reconstructed_img[i][j][0] = np.inner(ai,xi)
            
    cv2.imwrite('reconstructed.png',img2)  
    # if the user wants to use gradient descent
    if 0:
        # initialize w and b
        A= initialize_parameters(n,m)
        A = cof_max(x,y, A)
        
        #get column vector
        ycol =  y[:, np.newaxis]
        
        # run gradient descent in order to find optimal values for w and b
        A= gradient_descent(x, y, A, learning_rate, m , epochs)
        
    # calculate the final cost function
    c = Sr(y, demosaic(A, x))
    
    # print out the model details
    print('w:', A)
    #print('b:', b)
    print('cost:', c)

model(X1,X2,Y)
x=X1
y=Y
