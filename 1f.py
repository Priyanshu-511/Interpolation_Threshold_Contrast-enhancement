import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.io as sio
#to read .mat file
#https://stackoverflow.com/questions/874461/read-mat-files-in-python

def nearest_neighbour(img, h_new, w_new):
    h,w = img.shape[:2]
    r_idx = np.round(np.linspace(0,h-1,h_new)).astype(int)
    c_idx = np.round(np.linspace(0,w-1,w_new)).astype(int)
    return img[r_idx[:, None], c_idx]

def bilinear_resize(img, new_h, new_w):
    h, w = img.shape
    resize = np.zeros((new_h, new_w))
    row_ratio = (h-1) / (new_h-1)
    col_ratio = (w-1) / (new_w-1)

    for i in range(new_h):
        for j in range(new_w):
            x = row_ratio * i
            y = col_ratio * j

            x0 = int(np.floor(x)); x1 = min(x0+1, h-1)
            y0 = int(np.floor(y)); y1 = min(y0+1, w-1)

            dx, dy = x - x0, y - y0

            resize[i, j] = (img[x0,y0]*(1-dx)*(1-dy) +
                         img[x1,y0]*dx*(1-dy) +
                         img[x0,y1]*(1-dx)*dy +
                         img[x1,y1]*dx*dy)
    return resize

def cubic_interp(p, x):
    return p[1] + 0.5 * x*(p[2]-p[0] +
           x*(2*p[0]-5*p[1]+4*p[2]-p[3] +
           x*(3*(p[1]-p[2])+p[3]-p[0])))

def bicubic_resize(img, new_h, new_w):
    h, w = img.shape
    resize = np.zeros((new_h, new_w))
    row_ratio = (h-1)/(new_h-1)
    col_ratio = (w-1)/(new_w-1)

    for i in range(new_h):
        for j in range(new_w):
            x = row_ratio * i
            y = col_ratio * j
            x0 = int(np.floor(x))
            y0 = int(np.floor(y))
            dx, dy = x - x0, y - y0

            patch = np.zeros((4,4))
            for m in range(-1,3):
                for n in range(-1,3):
                    xm = min(max(x0+m,0),h-1)
                    yn = min(max(y0+n,0),w-1)
                    patch[m+1,n+1] = img[xm,yn]

            #interpolating along y for every row
            col_vals = np.array([cubic_interp(patch[k,:], dy) for k in range(4)])
            #interpolating result along x
            resize[i,j] = cubic_interp(col_vals, dx)
    return resize

def RMSE(a,b):
    return np.sqrt(np.mean((a-b)**2))


path = os.path.join(os.getcwd(),'data','interp','ct.mat')

data = sio.loadmat(path)

original = data['original']

subsampled = data['subsampled']

M, N = original.shape
m, n = subsampled.shape

enlarged_neighbour = nearest_neighbour(subsampled, M, N)    #to make subsampled size into original sample size
enlarged_bilinear = bilinear_resize(subsampled,M ,N )
enlarged_bicubic = bicubic_resize(subsampled, M, N)

cmap = plt.get_cmap('jet',256) 

fig, axes = plt.subplots(2,4, figsize=(15,10))
print(f"RMSE between original and nearest neighbour is: {RMSE(original,enlarged_neighbour)}")
print(f"RMSE between original and Bilinear Resize is: {RMSE(original,enlarged_bilinear)}")
print(f"RMSE between original and Bicubic Resize is: {RMSE(original,enlarged_bicubic)}")

# plt.subplot(2,4,1)
axes[0,0].imshow(original,cmap=cmap)
axes[0,0].set_title("Original Image")
axes[0,0].axis("off")
fig.colorbar(axes[0,0].images[0], ax=axes[0,0])

# plt.subplot(2,4,2)
axes[0,1].imshow(enlarged_neighbour, cmap)
axes[0,1].set_title("Nearest Neighbour \n Resize")
axes[0,1].axis("off")
fig.colorbar(axes[0,1].images[0], ax=axes[0,1])
# plt.colorbar()

# plt.subplot(2,4,3)
axes[0,2].imshow(enlarged_bilinear, cmap)
axes[0,2].set_title("Bilinear Resize")
axes[0,2].axis("off")
fig.colorbar(axes[0,2].images[0], ax=axes[0,2])
# plt.colorbar()

# plt.subplot(2,4,4)
axes[0,3].imshow(enlarged_bicubic, cmap)
axes[0,3].set_title("Bicubic Resize")
axes[0,3].axis("off")
fig.colorbar(axes[0,3].images[0], ax=axes[0,3])
# plt.colorbar()

diff_neighbour = original - enlarged_neighbour
diff_bilinear = original - enlarged_bilinear
diff_bicubic  = original - enlarged_bicubic
# plt.colorbar()

# plt.subplot(1,3,1)
axes[1,1].imshow(diff_neighbour, cmap)
axes[1,1].set_title("Nearest Neighbour \n Difference")
axes[1,1].axis("off")
fig.colorbar(axes[1,1].images[0], ax=axes[1,1])
# plt.colorbar()

# plt.subplot(1,3,2)
axes[1,2].imshow(diff_bilinear, cmap)
axes[1,2].set_title("Bilinear Difference")
axes[1,2].axis("off")
fig.colorbar(axes[1,2].images[0], ax=axes[1,2])
# plt.colorbar()

# plt.subplot(1,3,3)
axes[1,3].imshow(diff_bicubic, cmap)
axes[1,3].set_title("Bicubic Difference")
axes[1,3].axis("off")
fig.colorbar(axes[1,3].images[0], ax=axes[1,3])
# plt.colorbar()

axes[1,0].axis("off")

plt.savefig('1f.png')
plt.show()