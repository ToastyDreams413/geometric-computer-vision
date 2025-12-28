import numpy as np
from scipy.ndimage import distance_transform_edt

def distance_transform_alpha(mask: np.ndarray) -> np.ndarray:
    """
    Compute a smooth alpha map from a boolean mask using distance transform.
    mask: HxW boolean
    returns: HxW float alpha in [0,1]
    """
    mask = mask.astype(bool)
    # distance to nearest invalid pixel inside mask
    dist_in = distance_transform_edt(mask)
    # distance to nearest valid pixel outside mask
    dist_out = distance_transform_edt(~mask)
    alpha = dist_in / (dist_in + dist_out + 1e-8)
    return alpha


def blend_two_images(imgA: np.ndarray, maskA: np.ndarray, imgB: np.ndarray, maskB: np.ndarray) -> np.ndarray:
    """
    Blend two images on the same canvas using distance-transform alpha blending.
    imgA, imgB: HxW or HxWxC
    maskA, maskB: HxW boolean
    """
    assert imgA.shape == imgB.shape
    H, W = maskA.shape
    assert maskB.shape == (H, W)

    # alpha for overlap: prefer the one "more inside" its valid region
    alphaA = distance_transform_alpha(maskA)
    alphaB = distance_transform_alpha(maskB)

    # Combine: where only one is valid, use it. Where both valid, weighted mix.
    both = maskA & maskB
    onlyA = maskA & ~maskB
    onlyB = maskB & ~maskA

    if imgA.ndim == 2:
        out = np.zeros_like(imgA, dtype=np.float64)
        out[onlyA] = imgA[onlyA]
        out[onlyB] = imgB[onlyB]
        wA = alphaA[both]
        wB = alphaB[both]
        s = (wA + wB + 1e-8)
        out[both] = (wA * imgA[both] + wB * imgB[both]) / s
    else:
        out = np.zeros_like(imgA, dtype=np.float64)
        out[onlyA] = imgA[onlyA]
        out[onlyB] = imgB[onlyB]
        wA = alphaA[both][:, None]
        wB = alphaB[both][:, None]
        s = (wA + wB + 1e-8)
        out[both] = (wA * imgA[both] + wB * imgB[both]) / s

    # return uint8 if inputs look like images
    if np.issubdtype(imgA.dtype, np.integer):
        out = np.clip(out, 0, 255).astype(imgA.dtype)
    return out
