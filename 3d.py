import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Convert between RGB and YCbCr
# -------------------------------
def rgb2ycbcr(img):
    m = np.array([[ 0.299,  0.587,  0.114],
                  [-0.169, -0.331,  0.500],
                  [ 0.500, -0.419, -0.081]])
    shift = np.array([0, 128, 128])
    return (img @ m.T) + shift

def ycbcr2rgb(img):
    m = np.array([[1.0,  0.0,  1.402],
                  [1.0, -0.344, -0.714],
                  [1.0,  1.772,  0.0]])
    shift = np.array([0, 128, 128])
    return np.clip((img - shift) @ m.T, 0, 255)


def compute_cdf(data, bins):
    # compute histogram and normalized CDF.
    hist, bin_edges = np.histogram(data, bins=bins, range=(0,255))
    cdf = np.cumsum(hist).astype(float)
    cdf /= cdf[-1]  # normalize to [0,1]
    return hist, bin_edges, cdf

def match_histogram(source, reference, bins=256):
    # Match the histogram of source to that of reference.
    # Uses CDF matching + interpolation.
    # Compute histograms and CDFs
    _, bin_src, cdf_src = compute_cdf(source, bins)
    _, bin_ref, cdf_ref = compute_cdf(reference, bins)

    # Bin centers
    src_values = (bin_src[:-1] + bin_src[1:]) / 2
    ref_values = (bin_ref[:-1] + bin_ref[1:]) / 2

    # Build mapping: interpolate source CDF → reference values
    mapping = np.interp(cdf_src, cdf_ref, ref_values)

    # Apply mapping to all pixels in source
    matched = np.interp(source, src_values, mapping)
    return matched


def myHistMatch(src_img, ref_img, bins=256):    
    # Convert to YCbCr
    src_ycbcr = rgb2ycbcr(src_img.astype(np.float32))
    ref_ycbcr = rgb2ycbcr(ref_img.astype(np.float32))

    src_Y, src_Cb, src_Cr = [src_ycbcr[:,:,i] for i in range(3)]
    ref_Y, ref_Cb, ref_Cr = [ref_ycbcr[:,:,i] for i in range(3)]

    # Foreground mask (ignore near-black pixels)
    mask_src = np.any(src_img > 10, axis=2)
    mask_ref = np.any(ref_img > 10, axis=2)

    # Output channels initialized as copies
    out_Y, out_Cb, out_Cr = src_Y.copy(), src_Cb.copy(), src_Cr.copy()

    # Match each channel (Y, Cb, Cr)
    for channel_src, channel_ref, out_channel in [
        (src_Y, ref_Y, out_Y),
        (src_Cb, ref_Cb, out_Cb),
        (src_Cr, ref_Cr, out_Cr)
    ]:
        matched_vals = match_histogram(
            channel_src[mask_src].astype(np.uint8),
            channel_ref[mask_ref].astype(np.uint8),
            bins=bins
        )
        out_channel[mask_src] = matched_vals

    # Merge back and convert to RGB
    out = np.stack((out_Y, out_Cb, out_Cr), axis=2)
    out = ycbcr2rgb(out).astype(np.uint8)
    return out

def show_images_and_hist(src, ref, matched, title):
    fig, axs = plt.subplots(2, 3, figsize=(14,8))

    axs[0,0].imshow(src)
    axs[0,0].set_title("Source")
    axs[0,0].axis("off")

    axs[0,1].imshow(ref)
    axs[0,1].set_title("Reference")
    axs[0,1].axis("off")

    axs[0,2].imshow(matched)
    axs[0,2].set_title("Matched")
    axs[0,2].axis("off")

    axs[1,0].hist(src[:,:,0].ravel(), bins=256, color='blue')
    axs[1,0].set_title("Source Histogram (R)")

    axs[1,1].hist(ref[:,:,0].ravel(), bins=256, color='green')
    axs[1,1].set_title("Reference Histogram (R)")

    axs[1,2].hist(matched[:,:,0].ravel(), bins=256, color='red')
    axs[1,2].set_title("Matched Histogram (R)")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


src = (plt.imread("data/hist/retina.png")*255).astype(np.uint8)
ref = (plt.imread("data/hist/retinaRef.png")*255).astype(np.uint8)

# Default bins (64 is often good)
matched_default = myHistMatch(src, ref, bins=64)
show_images_and_hist(src, ref, matched_default, "Histogram Matching (bins=64)")

# Too few bins → coarse, blocky mapping
matched_small = myHistMatch(src, ref, bins=8)
show_images_and_hist(src, ref, matched_small, "Histogram Matching (bins=8)")

# Too many bins → noisy mapping
matched_large = myHistMatch(src, ref, bins=512)
show_images_and_hist(src, ref, matched_large, "Histogram Matching (bins=512)")
