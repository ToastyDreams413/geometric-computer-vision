import numpy as np
from .warping import compute_output_bounds, warp_image_inverse
from .blending import blend_two_images

def stitch_two_images(img1: np.ndarray, img2: np.ndarray, H_2_to_1: np.ndarray):
    """
    Stitch img1 and img2 into a panorama canvas.
    H_2_to_1 maps image2 -> image1.
    Returns:
      panorama (uint8 RGB), debug dict
    """
    out_shape, T, min_xy, max_xy = compute_output_bounds(img1.shape, img2.shape, H_2_to_1, pad=50)

    # Place img1 into canvas with translation T
    out_h, out_w = out_shape
    canvas1 = np.zeros((out_h, out_w, 3), dtype=img1.dtype)
    mask1 = np.zeros((out_h, out_w), dtype=bool)

    # Compute where img1 lands after translation
    tx, ty = int(T[0, 2]), int(T[1, 2])
    h1, w1 = img1.shape[:2]
    canvas1[ty:ty+h1, tx:tx+w1] = img1
    mask1[ty:ty+h1, tx:tx+w1] = True

    # Warp img2 into canvas using composite homography: T * H_2_to_1
    H2 = T @ H_2_to_1
    canvas2, mask2 = warp_image_inverse(img2, H2, out_shape)

    pano = blend_two_images(canvas1, mask1, canvas2, mask2)

    debug = {
        "canvas1": canvas1,
        "canvas2": canvas2,
        "mask1": mask1,
        "mask2": mask2,
        "T": T,
        "bounds_min": min_xy,
        "bounds_max": max_xy,
    }
    return pano, debug
