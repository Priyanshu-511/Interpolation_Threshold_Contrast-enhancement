import numpy as np
import matplotlib.pyplot as plt
import os

def myLinearContrastStretch(img):
    # If colored image, convert to grayscale for processing
    if img.ndim == 3:
        gray = img.mean(axis=2)   # grayscale for stretching
    else:
        gray = img

    # Scale float images [0,1] -> [0,255]
    if np.issubdtype(gray.dtype, np.floating) and gray.max() <= 1.0:
        gray = gray * 255

    gray = gray.astype(np.uint8)

    # Compute min and max
    I_min, I_max = np.min(gray), np.max(gray)

    # Stretch contrast
    stretched = (gray - I_min) * (255.0 / (I_max - I_min))
    stretched = np.clip(stretched, 0, 255).astype(np.uint8)

    return stretched

path = os.path.join(os.getcwd(), 'data', 'hist', 'leh.png')
orig = plt.imread(path)

# Apply contrast stretching
enhanced = myLinearContrastStretch(orig)

# Show images side by side
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(orig)  # show original in color
axes[0].set_title("Original Image")
axes[0].axis("off")

axes[1].imshow(enhanced, cmap="gray")  # enhanced in grayscale
axes[1].set_title("Contrast Image (Grayscale)")
axes[1].axis("off")

plt.show()

# Show histograms
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
if orig.ndim == 3:
    axes[0].hist(orig.ravel(), bins=256, range=(0, 255), color='gray')
else:
    axes[0].hist(orig.ravel(), bins=256, range=(0, 255), color='gray')
axes[0].set_title("Histogram Original")

axes[1].hist(enhanced.ravel(), bins=256, range=(0, 255), color='black')
axes[1].set_title("Histogram Contrast")

plt.savefig('3a.png')
plt.show()
