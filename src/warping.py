import numpy as np
from .interpolation import bilinear_interpolate

def warp_image_inverse(
    image: np.ndarray,
    H: np.ndarray,
    out_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Inverse-warp 'image' into an output canvas using homography H mapping src->dst.

    We fill destination pixels by sampling from source using H^{-1}.

    image: HxW or HxWxC
    H: 3x3 mapping source -> destination
    out_shape: (out_h, out_w)

    returns: (warped_image, mask) where mask is True where pixels are valid.
    """
    out_h, out_w = out_shape
    Hinv = np.linalg.inv(H)

    # Build grid in destination image
    xs, ys = np.meshgrid(np.arange(out_w), np.arange(out_h))
    flat = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], axis=0)  # 3 x (N)

    src = Hinv @ flat
    src_x = (src[0] / src[2]).reshape(out_h, out_w)
    src_y = (src[1] / src[2]).reshape(out_h, out_w)

    warped = bilinear_interpolate(image.astype(np.float64), src_x, src_y)

    # valid mask
    Hs, Ws = image.shape[:2]
    mask = (src_x >= 0) & (src_x <= Ws - 1) & (src_y >= 0) & (src_y <= Hs - 1)

    # keep same dtype as input
    if np.issubdtype(image.dtype, np.integer):
        warped = np.clip(warped, 0, 255).astype(image.dtype)

    return warped, mask


def compute_output_bounds(img1_shape, img2_shape, H_2_to_1: np.ndarray, pad: int = 50):
    """
    Compute a canvas big enough to hold img1 and warped img2.
    Returns:
      out_shape (H, W),
      translation homography T (to shift into positive coordinates),
      corners in canvas
    """
    h1, w1 = img1_shape[:2]
    h2, w2 = img2_shape[:2]

    # corners of img2 in its own coords
    c2 = np.array([[0, 0], [w2 - 1, 0], [w2 - 1, h2 - 1], [0, h2 - 1]], dtype=np.float64)
    # corners of img1 in its own coords
    c1 = np.array([[0, 0], [w1 - 1, 0], [w1 - 1, h1 - 1], [0, h1 - 1]], dtype=np.float64)

    # warp img2 corners into img1 coordinate system
    from .homography import apply_homography
    c2_w = apply_homography(H_2_to_1, c2)

    all_pts = np.vstack([c1, c2_w])
    min_xy = np.floor(all_pts.min(axis=0) - pad).astype(int)
    max_xy = np.ceil(all_pts.max(axis=0) + pad).astype(int)

    min_x, min_y = min_xy
    max_x, max_y = max_xy

    out_w = max_x - min_x + 1
    out_h = max_y - min_y + 1

    # translation to shift min corner to (0,0)
    T = np.array([
        [1, 0, -min_x],
        [0, 1, -min_y],
        [0, 0, 1],
    ], dtype=np.float64)

    return (out_h, out_w), T, (min_x, min_y), (max_x, max_y)
