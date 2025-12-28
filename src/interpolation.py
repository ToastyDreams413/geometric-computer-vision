import numpy as np

def bilinear_interpolate(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Bilinear interpolation on an image at floating-point coordinates (x, y).

    image: HxW or HxWxC
    x, y: arrays of same shape (float coordinates in image space)
    returns: interpolated values, shape x.shape (or x.shape + (C,))
    """
    if image.ndim == 2:
        image_ = image[..., None]
    else:
        image_ = image

    H, W, C = image_.shape

    x0 = np.floor(x).astype(np.int64)
    x1 = x0 + 1
    y0 = np.floor(y).astype(np.int64)
    y1 = y0 + 1

    x0c = np.clip(x0, 0, W - 1)
    x1c = np.clip(x1, 0, W - 1)
    y0c = np.clip(y0, 0, H - 1)
    y1c = np.clip(y1, 0, H - 1)

    Ia = image_[y0c, x0c]
    Ib = image_[y1c, x0c]
    Ic = image_[y0c, x1c]
    Id = image_[y1c, x1c]

    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)

    wa = wa[..., None]
    wb = wb[..., None]
    wc = wc[..., None]
    wd = wd[..., None]

    out = wa * Ia + wb * Ib + wc * Ic + wd * Id

    # Mask out samples that were truly out-of-bounds (not just clipped)
    oob = (x < 0) | (x > W - 1) | (y < 0) | (y > H - 1)
    if np.any(oob):
        out[oob] = 0.0

    if image.ndim == 2:
        return out[..., 0]
    return out
