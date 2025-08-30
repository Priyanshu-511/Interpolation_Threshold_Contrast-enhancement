import numpy as np
import matplotlib.pyplot as plt
import os

def rgb2ycbcr(img):
    # Convert RGB image to YCbCr (approx)
    m = np.array([[ 0.299,  0.587,  0.114],
                  [-0.169, -0.331,  0.500],
                  [ 0.500, -0.419, -0.081]])
    shift = np.array([0, 128, 128])
    return (img @ m.T) + shift

def ycbcr2rgb(img):
    # Convert YCbCr back to RGB
    m = np.array([[1.0,  0.0,  1.402],
                  [1.0, -0.344, -0.714],
                  [1.0,  1.772,  0.0]])
    shift = np.array([0, 128, 128])
    return np.clip((img - shift) @ m.T, 0, 255)

def clip_histogram(hist, clip_limit):
    # Clip histogram and redistribute excess
    excess = np.maximum(hist - clip_limit, 0).sum()
    hist = np.minimum(hist, clip_limit)
    # redistribute excess equally
    hist += excess // hist.size
    return hist

def myCLAHE(img, tile_size=8, clip_limit=40):
    # clip_limit: max bin height for clipping
    # Convert to YCbCr
    ycbcr = rgb2ycbcr(img.astype(np.float32))
    Y, Cb, Cr = ycbcr[:,:,0], ycbcr[:,:,1], ycbcr[:,:,2]
    
    h, w = Y.shape
    outY = np.zeros_like(Y)

    # number of tiles
    n_tiles_y = h // tile_size
    n_tiles_x = w // tile_size

    for i in range(n_tiles_y):
        for j in range(n_tiles_x):
            # tile region
            y0, y1 = i*tile_size, (i+1)*tile_size
            x0, x1 = j*tile_size, (j+1)*tile_size
            tile = Y[y0:y1, x0:x1].astype(np.uint8)

            # histogram
            hist, _ = np.histogram(tile.flatten(), bins=256, range=[0,256])

            # clip + redistribute
            hist = clip_histogram(hist, clip_limit)

            # normalize
            cdf = hist.cumsum()
            cdf = (cdf - cdf.min()) * 255 / (cdf.max() - cdf.min())
            cdf = cdf.astype(np.uint8)

            # map pixels
            outY[y0:y1, x0:x1] = cdf[tile]

    # Merge back Y with CbCr
    out = np.stack((outY, Cb, Cr), axis=2)
    out = ycbcr2rgb(out).astype(np.uint8)

    return out

def show_image_and_hist(orig, enhanced, title):
    # Show original/enhanced images and histograms
    fig, axs = plt.subplots(2, 2, figsize=(12,6))

    axs[0,0].imshow(orig)
    axs[0,0].set_title("Original")
    axs[0,0].axis("off")

    axs[0,1].imshow(enhanced)
    axs[0,1].set_title(title)
    axs[0,1].axis("off")

    axs[1,0].hist(orig[:,:,0].ravel(), bins=256, color='blue')
    axs[1,0].set_title("Original Histogram (R)")

    axs[1,1].hist(enhanced[:,:,0].ravel(), bins=256, color='red')
    axs[1,1].set_title(f"{title} Histogram (R)")

    plt.tight_layout()
    plt.show()

# Load images
img1 = (plt.imread("data/hist/canyon.png")*255).astype(np.uint8)
img2 = (plt.imread("data/hist/retina.png")*255).astype(np.uint8)

# Tuned CLAHE
enh1 = myCLAHE(img1, tile_size=8, clip_limit=40)
enh2 = myCLAHE(img2, tile_size=8, clip_limit=40)
show_image_and_hist(img1, enh1, "CLAHE (Tuned)")
show_image_and_hist(img2, enh2, "CLAHE (Tuned)")

# Large window (less contrast)
enh1_large = myCLAHE(img1, tile_size=32, clip_limit=40)
enh2_large = myCLAHE(img2, tile_size=32, clip_limit=40)
show_image_and_hist(img1, enh1_large, "CLAHE (Large Window)")
show_image_and_hist(img2, enh2_large, "CLAHE (Large Window)")

# Small window (more local contrast, noisy)
enh1_small = myCLAHE(img1, tile_size=4, clip_limit=40)
enh2_small = myCLAHE(img2, tile_size=4, clip_limit=40)
show_image_and_hist(img1, enh1_small, "CLAHE (Small Window)")
show_image_and_hist(img2, enh2_small, "CLAHE (Small Window)")

# Same window but half clip limit
enh1_halfclip = myCLAHE(img1, tile_size=8, clip_limit=20)
enh2_halfclip = myCLAHE(img2, tile_size=8, clip_limit=20)
show_image_and_hist(img1, enh1_halfclip, "CLAHE (Half Clip Limit)")
show_image_and_hist(img2, enh2_halfclip, "CLAHE (Half Clip Limit)")
