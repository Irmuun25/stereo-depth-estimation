"""Loader for the Middlebury multi-view datasets (e.g. templeRing)."""

import glob
import os.path as osp

import cv2
import numpy as np


def load_middlebury_data(data_dir):
    """Load images and cameras from a Middlebury `*_par.txt` file.

    Each line of the parameter file is:
        image_name k11 k12 k13 k21 k22 k23 k31 k32 k33 r11 ... r33 t1 t2 t3
    with p_cam = R @ p_world + T.

    Returns
    -------
    list of dict with keys "rgb" [H,W,3] uint8, "K" [3,3], "R" [3,3], "T" [3].
    """
    par_files = glob.glob(osp.join(data_dir, "*_par.txt"))
    assert len(par_files) == 1, f"Expected one *_par.txt file in {data_dir}"

    views = []
    with open(par_files[0]) as f:
        n = int(f.readline())
        for _ in range(n):
            parts = f.readline().split()
            vals = np.array(parts[1:], dtype=np.float64)
            bgr = cv2.imread(osp.join(data_dir, parts[0]))
            assert bgr is not None, f"Could not read {parts[0]}"
            views.append(
                {
                    "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                    "K": vals[0:9].reshape(3, 3),
                    "R": vals[9:18].reshape(3, 3),
                    "T": vals[18:21],
                }
            )
    return views
