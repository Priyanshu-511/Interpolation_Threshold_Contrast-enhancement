import numpy as np  
import matplotlib.pyplot as plt
import os

cmap = plt.get_cmap('gray',256)

def load_image(path):
    img = plt.imread(path)

    # If RGB = convert to grayscale
    if img.ndim == 3:
        img = img.mean(axis=2)

    # Scale floats in [0,1] to [0,255]
    print(img)
    if img.dtype == np.float32 or img.dtype == np.float64:
        if img.max() <= 1.0:
            img = (img * 255)

    return img.astype(np.uint8)


def manual_thresholding(img, threshold):
    binary = np.where(img > threshold, 255, 0).astype(np.uint8)

    # Display original and thresholded images
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.title("Original")
    plt.imshow(img, cmap)
    plt.colorbar()
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.title(f"Thresholded (T={threshold})")
    plt.imshow(binary, cmap)
    plt.axis("off")
    plt.colorbar()
    plt.show()

    return binary

  
image_paths = {
    "blackboard": ("data/thresh/blackboard.png", 60),
    "lilavati"  : ("data/thresh/lilavati.tif", 110),
    "qr"        : ("data/thresh/qr.png", 120),
    "receipt"   : ("data/thresh/receipt.png", 150),
}

for name, (path, th) in image_paths.items():
    path = os.path.join(os.getcwd(), path)
    img = load_image(path)
    manual_thresholding(img, th)
