"""Validate left-flange poses and apply any explicitly configured station bounds."""

import numpy as np


class WorkspaceViolation(RuntimeError):
    """An invalid flange pose or a violation of explicit station bounds."""


class Workspace:
    def __init__(self, station_profile=None):
        self._bounds = None
        if station_profile is not None:
            self._bounds = (np.array(station_profile.low, dtype=float),
                            np.array(station_profile.high, dtype=float))

    def check_pose(self, pose, phase):
        if phase not in ("motion", "close", "open"):
            raise ValueError(f"Unknown left-arm phase {phase!r}")
        T = np.asarray(pose, dtype=float)
        if (T.shape != (4, 4) or not np.isfinite(T).all()
                or not np.allclose(T[3], (0., 0., 0., 1.), atol=1e-6, rtol=0)):
            raise WorkspaceViolation("Invalid physical flange transform")
        R = T[:3, :3]
        if (not np.allclose(R.T @ R, np.eye(3), atol=1e-5, rtol=0)
                or abs(np.linalg.det(R) - 1.) > 1e-5):
            raise WorkspaceViolation("Invalid physical flange rotation")
        if self._bounds is None:
            return
        p = T[:3, 3]
        low, high = self._bounds
        if np.any(p < low) or np.any(p > high):
            raise WorkspaceViolation(
                f"{phase}：法兰超出现场配置的 XYZ 范围。实测或候选位置 mm "
                f"{np.round(1000 * p, 1).tolist()}, range {np.round(1000 * low, 1).tolist()} "
                f"to {np.round(1000 * high, 1).tolist()}")
