"""Two-view stereo: rectification, patch matching, disparity, and depth."""

import cv2
import numpy as np
import open3d as o3d

EPS = 1e-8


def homo_corners(h, w, H):
    """Return the bounding box of an h x w image after warping by homography H."""
    corners_bef = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    corners_aft = cv2.perspectiveTransform(corners_bef, H).squeeze(1)
    u_min, v_min = corners_aft.min(axis=0)
    u_max, v_max = corners_aft.max(axis=0)
    return u_min, u_max, v_min, v_max


def compute_right2left_transformation(R_wi, T_wi, R_wj, T_wj):
    """Transform from camera j (right) to camera i (left).

    Parameters
    ----------
    R_wi, R_wj : [3,3]
    T_wi, T_wj : [3,1]
        p_i = R_wi @ p_w + T_wi
        p_j = R_wj @ p_w + T_wj

    Returns
    -------
    R_ji : [3,3], T_ji : [3,1], B : float
        p_i = R_ji @ p_j + T_ji, and B is the baseline.
    """
    R_ji = R_wi @ R_wj.T
    T_ji = T_wi - R_ji @ T_wj
    B = float(np.linalg.norm(T_ji))
    return R_ji, T_ji, B


def compute_rectification_R(T_ji):
    """Rotation that aligns the epipole of view i with the +y axis.

    Returns
    -------
    [3,3]
        p_rect = R_irect @ p_i
    """
    e_i = T_ji.squeeze(-1) / (T_ji.squeeze(-1)[1] + EPS)

    R_irect = np.zeros((3, 3))
    R_irect[0, :] = np.cross(e_i, [0, 0, 1])
    R_irect[0, :] /= np.linalg.norm(R_irect[0, :])
    R_irect[1, :] = e_i / np.linalg.norm(e_i)
    R_irect[2, :] = np.cross(R_irect[0, :], R_irect[1, :])
    return R_irect


def rectify_2view(rgb_i, rgb_j, R_irect, R_jrect, K_i, K_j, u_padding=20, v_padding=20):
    """Warp both views into the rectified frame.

    Parameters
    ----------
    rgb_i, rgb_j : [H,W,3]
    R_irect, R_jrect : [3,3]
        p_rect_left = R_irect @ p_i, p_rect_right = R_jrect @ p_j
    K_i, K_j : [3,3]
        Original intrinsics.
    u_padding, v_padding : int
        Border cropped from the warped images to remove blank space.

    Returns
    -------
    rgb_i_rect, rgb_j_rect : [H',W',3]
    K_i_corr, K_j_corr : [3,3]
        Intrinsics of the rectified views.
    """
    assert rgb_i.shape == rgb_j.shape, "Both input images must have the same size"
    h, w = rgb_i.shape[:2]

    ui_min, ui_max, vi_min, vi_max = homo_corners(h, w, K_i @ R_irect @ np.linalg.inv(K_i))
    uj_min, uj_max, vj_min, vj_max = homo_corners(h, w, K_j @ R_jrect @ np.linalg.inv(K_j))

    # Distortion along u (the world vertical direction) is minor, so it is ignored.
    w_max = int(np.floor(max(ui_max, uj_max))) - u_padding * 2
    h_max = int(np.floor(min(vi_max - vi_min, vj_max - vj_min))) - v_padding * 2

    assert K_i[0, 2] == K_j[0, 2], "Both cameras must share the same cx"
    K_i_corr, K_j_corr = K_i.copy(), K_j.copy()
    K_i_corr[0, 2] -= u_padding
    K_i_corr[1, 2] -= vi_min + v_padding
    K_j_corr[0, 2] -= u_padding
    K_j_corr[1, 2] -= vj_min + v_padding

    H_i = K_i_corr @ R_irect @ np.linalg.inv(K_i)
    H_j = K_j_corr @ R_jrect @ np.linalg.inv(K_j)

    # OpenCV expects dsize as (width, height).
    rgb_i_rect = cv2.warpPerspective(rgb_i, H_i, dsize=(w_max, h_max))
    rgb_j_rect = cv2.warpPerspective(rgb_j, H_j, dsize=(w_max, h_max))
    return rgb_i_rect, rgb_j_rect, K_i_corr, K_j_corr


def image2patch(image, k_size):
    """Zero-padded k x k patch around every pixel.

    Parameters
    ----------
    image : [H,W,3]
    k_size : int
        Odd patch size; k_size = 1 is supported.

    Returns
    -------
    [H,W,k_size**2,3]
    """
    H, W, C = image.shape
    pad = k_size // 2
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0)
    patch_buffer = np.zeros((H, W, k_size**2, C), dtype=image.dtype)

    # Loop over the k^2 kernel offsets instead of the H*W pixels.
    idx = 0
    for dy in range(k_size):
        for dx in range(k_size):
            patch_buffer[:, :, idx, :] = padded[dy : dy + H, dx : dx + W, :]
            idx += 1
    return patch_buffer


def ssd_kernel(src, dst):
    """Sum of squared differences over patch pixels and RGB channels.

    src : [M,K*K,3], dst : [N,K*K,3] -> [M,N]
    """
    assert src.ndim == 3 and dst.ndim == 3
    assert src.shape[1:] == dst.shape[1:]
    diff = src[:, None, :, :] - dst[None, :, :, :]
    return np.sum(diff**2, axis=(2, 3))


def sad_kernel(src, dst):
    """Sum of absolute differences over patch pixels and RGB channels.

    src : [M,K*K,3], dst : [N,K*K,3] -> [M,N]
    """
    assert src.ndim == 3 and dst.ndim == 3
    assert src.shape[1:] == dst.shape[1:]
    diff = src[:, None, :, :] - dst[None, :, :, :]
    return np.sum(np.abs(diff), axis=(2, 3))


def zncc_kernel(src, dst):
    """Negative zero-mean normalized cross-correlation, summed over RGB channels.

    Negated so that lower is better, like SSD and SAD.
    src : [M,K*K,3], dst : [N,K*K,3] -> [M,N]
    """
    assert src.ndim == 3 and dst.ndim == 3
    assert src.shape[1:] == dst.shape[1:]

    src_zero = src - np.mean(src, axis=1, keepdims=True)
    dst_zero = dst - np.mean(dst, axis=1, keepdims=True)

    numerator = np.sum(src_zero[:, None, :, :] * dst_zero[None, :, :, :], axis=2)
    src_norm = np.sum(src_zero**2, axis=1)
    dst_norm = np.sum(dst_zero**2, axis=1)
    denominator = np.sqrt(src_norm[:, None, :] * dst_norm[None, :, :])

    zncc = np.sum(numerator / np.maximum(denominator, 1e-10), axis=2)
    return -zncc


def compute_disparity_map(rgb_i, rgb_j, d0, k_size=5, kernel_func=ssd_kernel):
    """Disparity map and left-right consistency mask from two rectified views.

    Parameters
    ----------
    rgb_i, rgb_j : [H,W,3]
    d0 : float
        Disparity offset from the difference in principal points (K_j[1,2] - K_i[1,2]).
    k_size : int
        Patch size.
    kernel_func : callable
        Patch cost function (ssd_kernel, sad_kernel, or zncc_kernel).

    Returns
    -------
    disp_map : [H,W] float64
        Disparity d = d0 + vL - vR.
    lr_consistency_mask : [H,W] float64
        1.0 where the match is left-right consistent, else 0.0.
    """
    h, w = rgb_i.shape[:2]

    patches_i = image2patch(rgb_i.astype(float) / 255.0, k_size)
    patches_j = image2patch(rgb_j.astype(float) / 255.0, k_size)

    vi_idx = np.arange(h)
    vj_idx = np.arange(h)
    disp_candidates = vi_idx[:, None] - vj_idx[None, :] + d0
    valid_disp_mask = disp_candidates > 0.0

    disp_map = np.zeros((h, w))
    lr_consistency_mask = np.zeros((h, w))

    for u in range(w):
        value = kernel_func(patches_i[:, u], patches_j[:, u])

        # Invalid (non-positive) disparities can never be selected.
        value[~valid_disp_mask] = value.max() + 1.0

        best_matched_right_pixel = value.argmin(axis=1)
        best_matched_left_pixel = value.argmin(axis=0)

        consistent = best_matched_left_pixel[best_matched_right_pixel] == vi_idx
        consistent &= valid_disp_mask[vi_idx, best_matched_right_pixel]

        disp_map[:, u] = disp_candidates[vi_idx, best_matched_right_pixel]
        lr_consistency_mask[:, u] = consistent

    return disp_map.astype("float64"), lr_consistency_mask.astype("float64")


def compute_dep_and_pcl(disp_map, B, K):
    """Depth map and back-projected point cloud in the camera frame.

    Parameters
    ----------
    disp_map : [H,W]
    B : float
        Baseline.
    K : [3,3]
        Camera intrinsics.

    Returns
    -------
    dep_map : [H,W]
    xyz_cam : [H,W,3]
    """
    H, W = disp_map.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    # Z = f * B / d
    dep_map = np.full((H, W), np.inf, dtype=np.float64)
    np.divide(fx * B, disp_map, out=dep_map, where=disp_map > 0)

    X, Y = np.meshgrid(np.arange(W), np.arange(H))
    x_cam = (X - cx) * dep_map / fx
    y_cam = (Y - cy) * dep_map / fy
    xyz_cam = np.dstack((x_cam, y_cam, dep_map))
    return dep_map, xyz_cam


def postprocess(
    dep_map,
    rgb,
    xyz_cam,
    R_wc,
    T_wc,
    consistency_mask=None,
    hsv_th=45,
    hsv_close_ksize=11,
    z_near=0.45,
    z_far=0.65,
):
    """Filter the point cloud and transform it to world coordinates.

    Removes the dark background, points outside [z_near, z_far], inconsistent
    matches, and statistical outliers.
    """
    # Foreground mask from the HSV value channel.
    mask_hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., -1]
    mask_hsv = (mask_hsv > hsv_th).astype(np.uint8) * 255
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hsv_close_ksize, hsv_close_ksize))
    mask_hsv = cv2.morphologyEx(mask_hsv, cv2.MORPH_CLOSE, morph_kernel).astype(float)

    mask_dep = ((dep_map > z_near) * (dep_map < z_far)).astype(float)

    mask = np.minimum(mask_dep, mask_hsv)
    if consistency_mask is not None:
        mask = np.minimum(mask, consistency_mask)

    # Statistical outlier removal.
    pcl_cam = xyz_cam.reshape(-1, 3)[mask.reshape(-1) > 0]
    o3d_pcd = o3d.geometry.PointCloud()
    o3d_pcd.points = o3d.utility.Vector3dVector(pcl_cam.reshape(-1, 3).copy())
    _, ind = o3d_pcd.remove_statistical_outlier(nb_neighbors=10, std_ratio=2.0)
    _pcl_mask = np.zeros(pcl_cam.shape[0])
    _pcl_mask[ind] = 1.0
    pcl_mask = np.zeros(xyz_cam.shape[0] * xyz_cam.shape[1])
    pcl_mask[mask.reshape(-1) > 0] = _pcl_mask
    mask = np.minimum(mask, pcl_mask.reshape(xyz_cam.shape[0], xyz_cam.shape[1]))

    pcl_cam = xyz_cam.reshape(-1, 3)[mask.reshape(-1) > 0]
    pcl_color = rgb.reshape(-1, 3)[mask.reshape(-1) > 0]

    # Camera frame -> world frame.
    pcl_world = (R_wc.T @ pcl_cam.T - R_wc.T @ T_wc).T
    return mask, pcl_world, pcl_cam, pcl_color


def two_view(view_i, view_j, k_size=5, kernel_func=ssd_kernel):
    """Full pipeline: rectify, match, compute depth, and build a world-frame point cloud."""
    R_wi, T_wi = view_i["R"], view_i["T"][:, None]
    R_wj, T_wj = view_j["R"], view_j["T"][:, None]

    R_ji, T_ji, B = compute_right2left_transformation(R_wi, T_wi, R_wj, T_wj)
    assert T_ji[1, 0] > 0, "View i must be the left view"

    R_irect = compute_rectification_R(T_ji)

    rgb_i_rect, rgb_j_rect, K_i_corr, K_j_corr = rectify_2view(
        view_i["rgb"],
        view_j["rgb"],
        R_irect,
        R_irect @ R_ji,
        view_i["K"],
        view_j["K"],
        u_padding=20,
        v_padding=20,
    )

    assert K_i_corr[1, 1] == K_j_corr[1, 1], "Both cameras must share the same fy"
    assert (K_i_corr[0] == K_j_corr[0]).all(), "Both cameras must share the same x intrinsics"
    assert rgb_i_rect.shape == rgb_j_rect.shape
    disp_map, consistency_mask = compute_disparity_map(
        rgb_i_rect,
        rgb_j_rect,
        d0=K_j_corr[1, 2] - K_i_corr[1, 2],
        k_size=k_size,
        kernel_func=kernel_func,
    )

    dep_map, xyz_cam = compute_dep_and_pcl(disp_map, B, K_i_corr)

    mask, pcl_world, pcl_cam, pcl_color = postprocess(
        dep_map,
        rgb_i_rect,
        xyz_cam,
        R_wc=R_irect @ R_wi,
        T_wc=R_irect @ T_wi,
        consistency_mask=consistency_mask,
        z_near=0.5,
        z_far=0.6,
    )

    return {
        "rgb_i_rect": rgb_i_rect,
        "rgb_j_rect": rgb_j_rect,
        "disp_map": disp_map,
        "consistency_mask": consistency_mask,
        "dep_map": dep_map,
        "pcl_world": pcl_world,
        "pcl_color": pcl_color,
    }
