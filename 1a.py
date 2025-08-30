import os
import matplotlib.pyplot as plt
import numpy as np

def myImageShrink(img, d):      # take an image and shrunk it down to dth pixel as per question
    img_new = img[::d,::d]
    return img_new

path = os.path.join(os.getcwd(),'data','interp','suit.png')   # to get a relative path for image then add path/data/interp/suit.png
print("image path =",path)  # to check the path of image

img = plt.imread(path)      # to read the image

if img.dtype != np.float32 and img.dtype != np.float64:     
    # to set precision in RGB value precision like from 0-255 or 0-1
    img = img.astype(float)

d1 = 2      #parameters to shrunk image
d2 = 3

shrunkImg1 = myImageShrink(img,d1)
#these image and shrunk it with these two parameter
shrunkImg2 = myImageShrink(img,d2)

cMap = plt.get_cmap('magma',256)      #decide colormap for image and shrunk image from https://matplotlib.org/stable/users/explain/colors/colormaps.html

fig,axes = plt.subplots(1, 3, figsize=(18, 6))      #3 subplots in one row

#original image
im0 = axes[0].imshow(img, cmap=cMap, aspect=1)
axes[0].set_title('Original Image')
axes[0].set_xlabel('Pixel X')
axes[0].set_ylabel('Pixel Y')
plt.colorbar(im0, ax=axes[0])

#shrunk 1st image
im1 = axes[1].imshow(shrunkImg1, cmap=cMap, aspect=1)
axes[1].set_title(f'Shrunk Image (d={d1})')
axes[1].set_xlabel('Pixel X')
axes[1].set_ylabel('Pixel Y')
plt.colorbar(im1, ax=axes[1])

#shrunk 2nd image
im2 = axes[2].imshow(shrunkImg2, cmap=cMap, aspect=1)
axes[2].set_title(f'Shrunk Image (d={d2})')
axes[2].set_xlabel('Pixel X')
axes[2].set_ylabel('Pixel Y')
plt.colorbar(im2, ax=axes[2])

#adjust layout to prevent overlap
plt.tight_layout()
plt.savefig('1a.png')   #save the image as 1a.png
plt.show()