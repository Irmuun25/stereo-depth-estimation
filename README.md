# Two-View Stereo Depth Estimation

Recovers dense depth and a 3D point cloud from two calibrated views. The pipeline rectifies the image pair, matches patches along the rectified columns, filters bad matches with a left-right consistency check, and converts disparity into metric depth. Three matching costs are compared: SSD, SAD, and ZNCC.

Built in Python with NumPy and OpenCV, and evaluated on the [Middlebury templeRing](https://vision.middlebury.edu/mview/) multi-view dataset.

![Final disparity map](figures/disparity_map.jpg)

## Pipeline

### 1. Camera configuration
From each view's world-to-camera extrinsics $(R_{w}, T_{w})$, compute the right-to-left transform

$$R_{ji} = R_{wi} R_{wj}^\top, \qquad T_{ji} = T_{wi} - R_{ji} T_{wj}, \qquad B = \lVert T_{ji} \rVert$$

where $B$ is the stereo baseline.

### 2. Two-view rectification
Build a rectifying rotation $R_{\text{rect}}$ that aligns the epipole with the image y-axis, then warp both views with the homographies

$$H_i = K_{i,\text{corr}} R_{\text{rect}} K_i^{-1}, \qquad H_j = K_{j,\text{corr}} (R_{\text{rect}} R_{ji}) K_j^{-1}$$

using `cv2.warpPerspective`. After rectification, matching points lie on the same image column.

![Input and rectified views](figures/rectification.jpg)

**Challenge:** the templeRing images are rotated 90°, so the baseline runs along the vertical image axis instead of the usual horizontal one. Keeping OpenCV's (width, height) order separate from NumPy's (H, W) indexing was key to avoiding cropped or transposed warps.

### 3. Patch extraction
`image2patch` zero-pads an `[H, W, 3]` image and returns every k×k neighborhood as an `[H, W, k², 3]` array. It is fully vectorized: it loops over the k² kernel offsets instead of the H×W pixels, and uses explicit slice bounds so the k = 1 case (no padding) works without special handling.

### 4. Matching costs and disparity
For each pixel in the left view, every candidate along the same rectified column is scored, and the lowest-cost candidate wins. Disparity is $d = v_L - v_R + d_0$, where $d_0$ corrects for the principal-point offset between the two rectified cameras. Candidates with invalid (non-positive) disparity are masked out.

Three vectorized cost kernels were implemented:
- **SSD** (sum of squared differences)
- **SAD** (sum of absolute differences)
- **ZNCC** (zero-mean normalized cross-correlation), which is robust to brightness and contrast changes

![Matching cost for one pixel and one column](figures/cost_curve.jpg)

### 5. Left-right consistency check
A match is kept only if matching back from the right view returns the original left pixel. This removes most occlusion and ambiguity errors.

![Left-right consistency mask](figures/lr_consistency.jpg)

### 6. Depth map and point cloud
Depth comes from $Z = f B / d$, and each pixel is back-projected to camera coordinates with

$$X = \frac{(u - c_x) Z}{f_x}, \qquad Y = \frac{(v - c_y) Z}{f_y}$$

![RGB, disparity, and depth](figures/depth_map.jpg)

## Results: comparing matching kernels
5×5 patches on the same rectified pair:

| Kernel | L-R consistent pixels | Mean disparity | Disparity std. dev. |
|---|---|---|---|
| SSD | **28.95%** | 621.38 | 172.70 |
| SAD | 28.75% | 624.04 | 172.46 |
| ZNCC | 26.15% | 617.73 | **164.37** |

SSD and SAD behave almost identically on this scene. ZNCC gives a smoother disparity spread (lowest standard deviation) but passes the left-right check slightly less often.

![Disparity by kernel](figures/disparity_kernels.jpg)
![Consistency by kernel](figures/consistency_kernels.jpg)

## Limitation: textureless regions
In a region of constant intensity $c$, every candidate disparity inside the region gives

$$\text{SSD}(d) = \sum_{p \in W} \big(I_L(p) - I_R(p - d)\big)^2 = \sum_{p \in W} (c - c)^2 = 0$$

so all candidates tie and the true match cannot be identified. SAD has the same problem, and ZNCC is undefined when a patch has zero variance. This is why the consistency masks are sparse on the dark, flat background and dense on the textured temple.

## Usage
```bash
git clone https://github.com/Irmuun25/stereo-depth-estimation.git
cd stereo-depth-estimation
pip install -r requirements.txt
```

Download the [templeRing dataset](https://vision.middlebury.edu/mview/data/) and unzip it so the images and `templeRing_par.txt` are in `data/templeRing/`. Then run:

```bash
python run.py --kernel ssd     # or sad, zncc
```

This prints the share of left-right consistent pixels and saves a results figure and a colored point cloud (`.ply`) to `outputs/`. Use `--view_i`, `--view_j`, and `--k_size` to try other view pairs and patch sizes.

## Repository structure
* `stereo/two_view_stereo.py`: Rectification, patch extraction, SSD/SAD/ZNCC kernels, disparity with L-R consistency, depth, and point cloud filtering.
* `stereo/dataloader.py`: Reads Middlebury images and camera parameters.
* `run.py`: Runs the full pipeline and saves the outputs.
* `figures/`: Result images used in this README.

## Tech stack
Python, NumPy, OpenCV, Open3D, Matplotlib

## About
This was a three-person team project for a university computer vision course, shared here with the instructor's permission. I implemented the camera configuration, the two-view rectification, and the patch extraction.
