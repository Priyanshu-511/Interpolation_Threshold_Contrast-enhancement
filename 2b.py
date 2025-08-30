import numpy as np
import matplotlib.pyplot as plt
import os

def load_image(path):
    img = plt.imread(path)

    # If RGB = convert to grayscale
    if img.ndim == 3:
        img = img.mean(axis=2)

    # Scale floats in [0,1] to [0,255]
    # print(img)
    if img.dtype == np.float32 or img.dtype == np.float64:
        if img.max() <= 1.0:
            img = (img * 255)

    return img.astype(np.uint8)

def otsu_thresholding(img):
    # Flatten image = compute histogram (256 bins for intensity levels)
    hist, bins = np.histogram(img.ravel(), bins=256, range=(0,256))
    
    total = img.size
    sum_total = np.dot(np.arange(256), hist)  # sum of all pixel intensities
    
    sumB, wB, max_var, threshold = 0.0, 0.0, 0.0, 0
    for t in range(256):
        wB += hist[t]               # weight background
        if wB == 0: 
            continue
        wF = total - wB             # weight foreground
        if wF == 0: 
            break
        sumB += t * hist[t]
        mB = sumB / wB              # mean background
        mF = (sum_total - sumB) / wF  # mean foreground
        # inter-class variance
        var_between = wB * wF * (mB - mF) ** 2
        if var_between > max_var:
            max_var = var_between
            threshold = t
    
    # Apply threshold
    binary = np.where(img > threshold, 255, 0).astype(np.uint8)
    
    # Show images
    plt.figure(figsize=(10,5))
    
    plt.subplot(1,2,1)
    plt.title("Original")
    plt.imshow(img, cmap="gray")
    plt.axis("off")
    
    plt.subplot(1,2,2)
    plt.title(f"Otsu Thresholded (T={threshold})")
    plt.imshow(binary, cmap="gray")
    plt.axis("off")
    
    plt.show()
    
    return binary, threshold

  
image_paths = {
    "blackboard": ("data/thresh/blackboard.png"),
    "lilavati"  : ("data/thresh/lilavati.tif"),
    "qr"        : ("data/thresh/qr.png"),
    "receipt"   : ("data/thresh/receipt.png"),
}

for name, (path) in image_paths.items():
    path = os.path.join(os.getcwd(), path)
    img = load_image(path)
    otsu_thresholding(img)
