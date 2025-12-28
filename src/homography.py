import numpy as np

def compute_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """
    Compute homography H s.t. [x';y';1] ~ H [x;y;1] using DLT.

    src_pts: Nx2
    dst_pts: Nx2
    returns: 3x3 homography matrix
    """
    src_pts = np.asarray(src_pts, dtype=np.float64)
    dst_pts = np.asarray(dst_pts, dtype=np.float64)

    assert src_pts.shape == dst_pts.shape
    assert src_pts.shape[0] >= 4 and src_pts.shape[1] == 2

    N = src_pts.shape[0]
    A = []

    for i in range(N):
        x, y = src_pts[i]
        xp, yp = dst_pts[i]
        A.append([-x, -y, -1,  0,  0,  0, x * xp, y * xp, xp])
        A.append([ 0,  0,  0, -x, -y, -1, x * yp, y * yp, yp])

    A = np.asarray(A, dtype=np.float64)

    # Solve Ah = 0 via SVD; h is last right-singular vector
    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1]
    H = h.reshape(3, 3)

    # Normalize
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Apply homography to Nx2 points.
    """
    pts = np.asarray(pts, dtype=np.float64)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    ph = np.hstack([pts, ones])  # Nx3
    q = (H @ ph.T).T             # Nx3
    q = q[:, :2] / q[:, 2:3]
    return q
