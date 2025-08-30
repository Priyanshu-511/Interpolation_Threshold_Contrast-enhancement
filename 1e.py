import numpy as np
import matplotlib.pyplot as plt
import os

def myImageRotationUsingBilinearInterp(img, angle):
    M,N = img.shape[:2]
    rotation = np.zeros_like(img)       #it's an empty image
    rad = np.deg2rad(angle)

    for i in range(M):
        for j in range(N):
            #checking initial x and y coordinate of image
            X = np.cos(rad)*(i-M//2) + np.sin(rad)*(j-N//2) + M//2
            y = -np.sin(rad)*(i-M//2) + np.cos(rad)*(j-N//2) + N//2

            if X>=0 and X<M-1 and y>= 0 and y<N-1:
                x1, y1 = int(np.floor(X)), int(np.floor(y))
                x2, y2 = x1+1, y1+1
                dx, dy = X-x1, y-y1

                Q11 = img[x1,y1]
                Q12 = img[x1,y2]
                Q21 = img[x2,y1]
                Q22 = img[x2,y2]

                rotation[i,j] = (Q11 * (1-dx)*(1-dy) +
                                Q21 * dx*(1-dy) +
                                Q12 * (1-dx)*dy +
                                Q22 * dx*dy)
    
    return rotation

def myImageRotationUsingNearestNeighborInterp(img, angle):
    M,N = img.shape[:2]
    rotation = np.zeros_like(img)       #empty image
    rad = np.deg2rad(angle)

    for i in range(M):
        for j in range(N):
            X = i - M//2
            y = j - N//2
            X_src = np.cos(rad) * X + np.sin(rad) * y + M//2
            y_src = -np.sin(rad) * X + np.cos(rad) * y + N//2

            X_new = int(np.round(X_src))
            y_new = int(np.round(y_src))

            if X_new >= 0 and X_new < M and y_new >= 0 and y_new < N:
                rotation[i, j] = img[X_new, y_new]

    return rotation

path = os.path.join(os.getcwd(),'data','interp','main.png')

img = plt.imread(path)
if img.dtype != np.float32 and img.dtype != np.float64:
    img = img.astype(float)

angle = -5

rot_bilinear = myImageRotationUsingBilinearInterp(img, angle)

rot_neighbour = myImageRotationUsingNearestNeighborInterp(img, angle)

fig, axes = plt.subplots(1, 3, figsize=(15,5))

plt.subplot(1,3,1)
plt.imshow(img,cmap=plt.get_cmap('jet',256))
plt.title("Original Image")
plt.colorbar()
axes[0].set_xlabel("Pixels X")
axes[0].set_ylabel("Pixels Y")

plt.subplot(1,3,2)
plt.imshow(rot_bilinear,cmap=plt.get_cmap('jet',256))
plt.title("Rotation - Bilinear Interpolation")
plt.colorbar()
axes[1].set_xlabel("Pixels X")
axes[1].set_ylabel("Pixels Y")

plt.subplot(1,3,3)
plt.imshow(rot_neighbour,cmap=plt.get_cmap('jet',256))
plt.title("Rotation - Neighbour Interpolation")
plt.colorbar()
axes[2].set_xlabel("Pixels X")
axes[2].set_ylabel("Pixels Y")

plt.tight_layout()
plt.savefig('1e.png')
plt.show()
