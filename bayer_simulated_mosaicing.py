##########################################################################
# Converting RGB (ground-truth) images into Bayer images of 4 types 
#
# Written by Sabrina Punjani, 2023
#
#
##########################################################################


# import required library
import cv2


rgbval = {
    'r':(1, 0, 0),
    'g':(0, 1, 0),
    'b':(0,0,1) 
}

    
# read the input image
filename ='photo.jpg'
img1 = cv2.imread('photos/photo.jpg')
img2 = cv2.imread('photos/photo.jpg')
img3 = cv2.imread('photos/photo.jpg')
img4 = cv2.imread('photos/photo.jpg')



#get pixel dimentions
x_max=img1.shape[1]
y_max=img1.shape[0]

######################## modify colors to rggb ###################################
for i in range(y_max):
    for j in range(x_max):
        if i%2 == 0:
            if j%2 ==0: #red
                img1[i][j] = img1[i][j]*rgbval['r']
            else: #green
                img1[i][j] = img1[i][j]*rgbval['g']
        else:
            if j%2 ==0: #green
                img1[i][j] = img1[i][j]*rgbval['g']
            else: #blue
                img1[i][j] = img1[i][j]*rgbval['b']
            
            
        

#save the modified image
cv2.imwrite('rggb'+filename,img1)
#cv2.imshow(img1)
######################## modify colors to gbrg ###################################
for i in range(y_max ):
    for j in range(x_max ):
        if i%2 == 0:
            if i%2 ==0: #green
                img1[i][j] = img1[i][j]*rgbval['g']
            else: #blue
                img1[i][j] = img1[i][j]*rgbval['b']
        else:
            if i%2 ==0: #red
                img1[i][j] = img1[i][j]*rgbval['r']
            else: #green
                img1[i][j] = img1[i][j]*rgbval['g']
            
    

#save the modified image
cv2.imwrite('gbrg'+filename,img2)

######################## modify colors to grbg ###################################
for i in range(y_max ):
    for j in range(x_max ):
        if i%2 == 0:
            if i%2 ==0: #green
                img1[i][j] = img1[i][j]*rgbval['g']
            else: #red
                img1[i][j] = img1[i][j]*rgbval['r']
        else:
            if i%2 ==0: #blue
                img1[i][j] = img1[i][j]*rgbval['b']
            else: #green
                img1[i][j] = img1[i][j]*rgbval['g']
            

#save the modified image
cv2.imwrite('grbg'+filename,img3)

######################## modify colors to bggr ###################################
for i in range(y_max ):
    for j in range(x_max ):
        if i%2 == 0:
            if i%2 ==0: #blue
                img1[i][j] = img1[i][j]*rgbval['b']
            else: #green
                img1[i][j] = img1[i][j]*rgbval['g']
        else:
            if i%2 ==0: #green
                img1[i][j] = img1[i][j]*rgbval['g']
            else: #red
                img1[i][j] = img1[i][j]*rgbval['r']
            
    

#save the modified image
cv2.imwrite('bggr'+filename,img4)



cv2.waitKey(0)
cv2.destroyAllWindows()
