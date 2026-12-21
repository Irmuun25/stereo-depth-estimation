"""Run two-view stereo on a Middlebury dataset and save the results."""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from stereo.dataloader import load_middlebury_data
from stereo.two_view_stereo import sad_kernel, ssd_kernel, two_view, zncc_kernel

KERNELS = {"ssd": ssd_kernel, "sad": sad_kernel, "zncc": zncc_kernel}


def rot(img):
    # templeRing is captured sideways; rotate for upright display.
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/templeRing", help="folder with images and *_par.txt")
    parser.add_argument("--view_i", type=int, default=0, help="index of the left view")
    parser.add_argument("--view_j", type=int, default=3, help="index of the right view")
    parser.add_argument("--kernel", choices=KERNELS, default="ssd")
    parser.add_argument("--k_size", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    views = load_middlebury_data(args.data)
    res = two_view(views[args.view_i], views[args.view_j], args.k_size, KERNELS[args.kernel])

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"L-R consistent pixels: {res['consistency_mask'].mean() * 100:.2f}%")

    fig, ax = plt.subplots(1, 4, figsize=(18, 6))
    ax[0].imshow(rot(res["rgb_i_rect"]))
    ax[0].set_title("Rectified left view")
    im = ax[1].imshow(rot(res["disp_map"]), cmap="plasma")
    ax[1].set_title(f"Disparity ({args.kernel.upper()})")
    fig.colorbar(im, ax=ax[1])
    ax[2].imshow(rot(res["consistency_mask"]))
    ax[2].set_title("L-R consistency mask")
    dep = np.where(np.isfinite(res["dep_map"]), res["dep_map"], np.nan)
    im = ax[3].imshow(rot(dep))
    ax[3].set_title("Depth")
    fig.colorbar(im, ax=ax[3])
    fig.tight_layout()
    fig.savefig(args.out / f"results_{args.kernel}.png", dpi=150)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(res["pcl_world"])
    pcd.colors = o3d.utility.Vector3dVector(res["pcl_color"].astype(np.float64) / 255.0)
    o3d.io.write_point_cloud(str(args.out / f"point_cloud_{args.kernel}.ply"), pcd)
    print(f"Saved figures and point cloud to {args.out}/")


if __name__ == "__main__":
    main()
