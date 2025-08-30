import numpy as np
import matplotlib.pyplot as plt
import os

def load_image(path):
    img = plt.imread(path)

    # If RGB = convert to grayscale
    if img.ndim == 3:
        img = img.mean(axis=2)

    # Scale floats in [0,1] to [0,255]
    if np.issubdtype(img.dtype, np.floating) and img.max() <= 1.0:
        img = img * 255

    return img.astype(np.uint8)


def adaptive_thresholding(img, block_size=15, offset=10):
    # block_size: size of local neighborhood (must be odd).
    # offset: constant subtracted from mean.

    # Ensure grayscale [0,255]
    if img.ndim == 3:
        img = img.mean(axis=2)
    if np.issubdtype(img.dtype, np.floating) and img.max() <= 1.0:
        img = img * 255
    img = img.astype(np.uint8)

    # Pad image for borders
    pad = block_size // 2
    padded = np.pad(img, pad, mode='reflect')

    # Compute local mean with convolution-like sliding window
    local_sum = np.zeros_like(img, dtype=np.float32)
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            region = padded[i:i+block_size, j:j+block_size]
            local_sum[i, j] = np.sum(region)

    local_mean = local_sum / (block_size * block_size)

    # Per-pixel threshold map
    threshold_map = local_mean - offset

    # Apply threshold
    binary = (img > threshold_map).astype(np.uint8) * 255

    # Plot results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img, cmap=plt.get_cmap("gray"))
    axes[0].set_title("Original")
    axes[0].axis("off")

    im1 = axes[1].imshow(threshold_map, cmap=plt.get_cmap("viridis",256))
    axes[1].set_title("Per-pixel Thresholds")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1])

    axes[2].imshow(binary, cmap=("gray"))
    axes[2].set_title(f"Adaptive Thresholded\n(block={block_size}, offset={offset})")
    axes[2].axis("off")

    plt.show()

    return binary, threshold_map


image_paths = {
    "blackboard": ("data/thresh/blackboard.png", 25, 10),
    "lilavati"  : ("data/thresh/lilavati.tif",   25, 10),
    "qr"        : ("data/thresh/qr.png",        15, 5),
    "receipt"   : ("data/thresh/receipt.png",   35, 15),
}

for name, (path, block, offset) in image_paths.items():
    path = os.path.join(os.getcwd(), path)
    img = load_image(path)
    print(f"\nProcessing {name}...")
    binary, thresholds = adaptive_thresholding(img, block_size=block, offset=offset)
