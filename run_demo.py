import argparse
import os

import numpy as np

from src.io_utils import read_rgb, save_rgb
from src.matching import ransac_homography
from src.panorama import stitch_two_images

def main():
    parser = argparse.ArgumentParser(description="Geometric CV: stitch two images into a panorama.")
    parser.add_argument("--img1", required=True, help="Path to first image (reference)")
    parser.add_argument("--img2", required=True, help="Path to second image (will be warped into img1)")
    parser.add_argument("--out", default="assets/results/panorama.png", help="Output panorama path")
    parser.add_argument("--save_debug", action="store_true", help="Also save intermediate canvases")
    args = parser.parse_args()

    img1 = read_rgb(args.img1)
    img2 = read_rgb(args.img2)

    H_2_to_1, inliers, pts1, pts2 = ransac_homography(img1, img2)
    pano, dbg = stitch_two_images(img1, img2, H_2_to_1)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_rgb(args.out, pano)
    print(f"Saved panorama to: {args.out}")
    print(f"Inliers: {int(inliers.sum())}/{len(inliers)}")

    if args.save_debug:
        save_rgb("assets/results/canvas1.png", dbg["canvas1"])
        save_rgb("assets/results/canvas2_warped.png", dbg["canvas2"])
        # masks as images
        mask1 = (dbg["mask1"].astype(np.uint8) * 255)
        mask2 = (dbg["mask2"].astype(np.uint8) * 255)
        from PIL import Image
        Image.fromarray(mask1).save("assets/results/mask1.png")
        Image.fromarray(mask2).save("assets/results/mask2.png")
        print("Saved debug outputs to assets/results/")

if __name__ == "__main__":
    main()
