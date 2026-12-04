"""Seam smoothing for the stitched LHOB trajectory."""

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def gaussian_smooth_trajectory(all_poses, sigma_t=10.0, sigma_r=4.0):
    """Decoupled temporal Gaussian smoothing of a stitched trajectory.

    Translations are filtered with a wide kernel and rotations (weighted mean
    on SO(3)) with a narrow one, which removes chunk-seam discontinuities
    without lagging real turns.

    Args:
        all_poses: list of [4, 4] camera-to-world matrices in frame order.
        sigma_t: translation bandwidth in frames (0 disables).
        sigma_r: rotation bandwidth in frames (0 disables).
    Returns:
        list of [4, 4] camera-to-world matrices.
    """
    from scipy.ndimage import gaussian_filter1d

    n = len(all_poses)
    if n == 0:
        return list(all_poses)
    T = np.array([P[:3, 3] for P in all_poses], dtype=float)
    if sigma_t and sigma_t > 0:
        T = gaussian_filter1d(T, sigma=float(sigma_t), axis=0, mode="nearest")

    Rmats = [np.asarray(P[:3, :3], dtype=float) for P in all_poses]
    if sigma_r and sigma_r > 0:
        Rs = Rot.from_matrix(np.stack(Rmats))
        W = int(np.ceil(3 * sigma_r))
        smoothed = []
        for g in range(n):
            lo, hi = max(0, g - W), min(n, g + W + 1)
            w = np.exp(-0.5 * ((np.arange(lo, hi) - g) / float(sigma_r)) ** 2)
            smoothed.append(Rs[lo:hi].mean(weights=w).as_matrix())
        Rmats = smoothed

    out = []
    for g in range(n):
        M = np.eye(4)
        M[:3, :3] = Rmats[g]
        M[:3, 3] = T[g]
        out.append(M)
    return out
