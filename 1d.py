import numpy as np
import matplotlib.pyplot as plt
import os

def myBicubicInterpolation(img, scale):
    M = img.shape[0]
    N = img.shape[1]
    newM = scale*(M-1)+1
    newN = scale*(N-1)+1
    resize = np.zeros((newM,newN))
    resize.dtype = float
    
    r_idx = np.linspace(0, M-1, newM)
    c_idx = np.linspace(0, N-1, newN)

    def cubic_weight(t, a=-0.5):
        t = abs(t)
        if t < 1:
            return (a + 2) * (t**3) - (a + 3) * (t**2) + 1
        elif t < 2:
            return a * (t**3) - 5*a*(t**2) + 8*a*t - 4*a
        else:
            return 0

    for i, r in enumerate(r_idx):
        x1 = int(np.floor(r))
        dx = r - x1

        for j, c in enumerate(c_idx):
            y1 = int(np.floor(c))
            dy = c - y1

            value = 0.0
            for m in range(-1, 3):
                for n in range(-1, 3):
                    xm = min(max(x1 + m, 0), M-1)
                    yn = min(max(y1 + n, 0), N-1)
                    weight = cubic_weight(dx - m) * cubic_weight(dy - n)
                    value += img[xm, yn] * weight

            resize[i, j] = value

    return np.clip(resize, 0, 255)



path = os.path.join(os.getcwd(), 'data', 'interp', 'random.png')
print(path)

img = plt.imread(path)      #here i will read the image

if img.dtype != np.float32 and img.dtype != np.float64:
    img = img.astype(float)         #to set precision on image for RGB value

resize = myBicubicInterpolation(img, 300)

cmap = plt.get_cmap("jet",256)

fig, axes = plt.subplots(1,2,figsize=(12,6))

plt.subplot(1,2,1)
plt.imshow(img, cmap)
plt.title("Original Image")
plt.colorbar()

plt.subplot(1,2,2)
plt.imshow(resize, cmap)
plt.title("Bicubic Interpolation Enlarged")
plt.colorbar()

plt.savefig('1d.png')
plt.tight_layout()
plt.show()

# take upto 1-2 minutes to show image