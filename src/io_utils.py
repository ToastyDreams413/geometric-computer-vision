import cv2
import numpy as np

def read_rgb(path: str) -> np.ndarray:
    """
    Read image as RGB uint8.
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def save_rgb(path: str, img: np.ndarray) -> None:
    """
    Save RGB image.
    """
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)
