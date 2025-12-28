import cv2
import numpy as np

def orb_match_points(img1_rgb: np.ndarray, img2_rgb: np.ndarray, max_features: int = 2000):
    """
    Returns matched point arrays (pts1, pts2) in pixel coordinates.
    img1_rgb, img2_rgb: uint8 RGB
    """
    img1 = cv2.cvtColor(img1_rgb, cv2.COLOR_RGB2GRAY)
    img2 = cv2.cvtColor(img2_rgb, cv2.COLOR_RGB2GRAY)

    orb = cv2.ORB_create(nfeatures=max_features)

    k1, d1 = orb.detectAndCompute(img1, None)
    k2, d2 = orb.detectAndCompute(img2, None)
    if d1 is None or d2 is None or len(k1) < 4 or len(k2) < 4:
        raise ValueError("Not enough features detected for ORB matching.")

    # Hamming distance for ORB
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(d1, d2, k=2)

    # Lowe's ratio test
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 8:
        raise ValueError(f"Not enough good matches after ratio test: {len(good)}")

    pts1 = np.float32([k1[m.queryIdx].pt for m in good])
    pts2 = np.float32([k2[m.trainIdx].pt for m in good])
    return pts1, pts2


def ransac_homography(img1_rgb: np.ndarray, img2_rgb: np.ndarray):
    """
    Compute H_2_to_1 mapping image2 -> image1 using ORB matches + RANSAC.
    Returns:
      H_2_to_1 (3x3), inlier_mask (Nx1 uint8), pts1, pts2
    """
    pts1, pts2 = orb_match_points(img1_rgb, img2_rgb)

    # findHomography expects src->dst; we want pts2 -> pts1
    H_2_to_1, inliers = cv2.findHomography(pts2, pts1, method=cv2.RANSAC, ransacReprojThreshold=3.0)

    if H_2_to_1 is None:
        raise ValueError("cv2.findHomography failed to estimate a homography.")

    return H_2_to_1.astype(np.float64), inliers, pts1, pts2
