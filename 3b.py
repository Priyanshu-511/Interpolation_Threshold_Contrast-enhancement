import numpy as np
import matplotlib.pyplot as plt
import os

def myHistEqualizeColor(img):
    # Ensure values are in [0,255]
    if np.issubdtype(img.dtype, np.floating) and img.max() <= 1.0:
        img = img * 255
    img = img.astype(np.uint8)

    # Process each channel separately
    out = np.zeros_like(img)
    for c in range(img.shape[2]):
        flat = img[..., c].ravel()

        hist, bins = np.histogram(flat, bins=256, range=[0, 256])
        cdf = hist.cumsum()
        cdf_normalized = cdf * 255 / cdf[-1]

        equalized = np.interp(flat, bins[:-1], cdf_normalized)
        out[..., c] = equalized.reshape(img[..., c].shape).astype(np.uint8)

    return img, out


# Load image
path = os.path.join(os.getcwd(), 'data', 'hist', 'leh.png')
orig = plt.imread(path)

# Apply histogram equalization (per channel)
original, enhanced = myHistEqualizeColor(orig)

# Show images side by side
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(original)   # show original in color
axes[0].set_title("Original Image")
axes[0].axis("off")

axes[1].imshow(enhanced)   # show enhanced in color
axes[1].set_title("Histogram Equalized (Color)")
axes[1].axis("off")

plt.show()

# Show histograms for RGB channels
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
colors = ['r', 'g', 'b']
titles = ["Original", "Equalized"]

for i, (img, title_col) in enumerate([(original, "Original"), (enhanced, "Equalized")]):
    for c, col in enumerate(colors):
        axes[i, c].hist(img[..., c].ravel(), bins=256, range=(0, 255), color=col)
        axes[i, c].set_title(f"{title_col} - {col.upper()} channel")

plt.tight_layout()
plt.savefig('3b.png')
plt.show()
