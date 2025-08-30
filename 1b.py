import numpy as np              #for matrix
import matplotlib.pyplot as plt
import os

def myNearestNeighborInterpolation(img,scale):
    M = img.shape[0]    #number of rows
    N = img.shape[1]     #number of columns

    newM = scale * (M - 1) + 1      
    newN = scale * (N - 1) + 1

    r_idx = np.linspace(0, M-1, newM)
    c_idx = np.linspace(0, N-1, newN)

    r_nn = np.round(r_idx).astype(int)
    c_nn = np.round(c_idx).astype(int)

    enlarged_img = img[r_nn[:, None], c_nn[None, :]]
    return enlarged_img

path = os.path.join(os.getcwd(),'data','interp','random.png')
print(path)

img = plt.imread(path)

if img.dtype != np.float32 and img.dtype != np.float64:
    img = img.astype(float)

enlarged = myNearestNeighborInterpolation(img, 300)

cmap = plt.get_cmap("jet",256)

fig, axes = plt.subplots(1,2,figsize=(12,6))

plt.subplot(1,2,1)
plt.imshow(img, cmap="jet")
plt.title("Original Image")
axes[0].set_xlabel("Pixels X")
axes[0].set_ylabel("Pixels Y")
plt.colorbar()

plt.subplot(1,2,2)
plt.imshow(enlarged, cmap="jet")
plt.title("Nearest-Neighbor Interpolation")
axes[1].set_xlabel("Pixels X")
axes[1].set_ylabel("Pixels Y")
plt.colorbar()

plt.tight_layout()
plt.savefig('1b.png')
plt.show()
