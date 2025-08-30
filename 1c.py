import numpy as np
import matplotlib.pyplot as plt
import os

def myBilinearInterpolation(img, scale):
    M = img.shape[0]
    N = img.shape[1]
    newM = scale*(M-1)+1
    newN = scale*(N-1)+1
    resize = np.zeros((newM,newN))
    resize.dtype = float
    
    r_idx = np.linspace(0, M-1, newM)
    c_idx = np.linspace(0, N-1, newN)

    for i, r in enumerate(r_idx):
        x1 = int(np.floor(r))
        x2 = min(x1+1, M-1)
        dx = r-x1

        for j, c in enumerate(c_idx):
            y1 = int(np.floor(c))
            y2 = min(y1+1, N-1)
            dy = c-y1

            Q11 = img[x1,y1]
            Q12 = img[x1,y2]
            Q21 = img[x2,y1]
            Q22 = img[x2,y2]

            resize[i,j] = (Q11 * (1 - dx) * (1 - dy) + 
                           Q21 * dx * (1 - dy) + Q12 * (1 - dx) * dy +
                           Q22 * dx * dy)

    return resize


path = os.path.join(os.getcwd(), 'data', 'interp', 'random.png')
print(path)

img = plt.imread(path)      #here i will read the image

if img.dtype != np.float32 and img.dtype != np.float64:
    img = img.astype(float)         #to set precision on image for RGB value

resize = myBilinearInterpolation(img, 300)

cmap = plt.get_cmap("jet",256)

fig, axes = plt.subplots(1,2,figsize=(12,6))

plt.subplot(1,2,1)
plt.imshow(img, cmap="jet")
plt.title("Original Image")
plt.colorbar()

plt.subplot(1,2,2)
plt.imshow(resize, cmap="jet")
plt.title("Bilinear Interpolation Enlarged")
plt.colorbar()

plt.savefig('1c.png')
plt.tight_layout()
plt.show()