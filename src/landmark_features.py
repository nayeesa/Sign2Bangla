"""
landmark_features.py
Shared feature-building code for the landmark SVM.
The final model, the test evaluation and the demo app all import this one function,
so the preprocessing can never differ between them.
"""

import numpy as np


def norm_xy(X):
    """
    Input:  array of shape (samples, 63) holding x00, y00, z00, ... x20, y20, z20.
    Output: array of shape (samples, 42):
            - the wrist (landmark 0) is moved to (0, 0)
            - everything is divided by the wrist-to-middle-knuckle distance (landmark 9)
            - only x and y are kept (z is dropped)
    """
    X = np.asarray(X, dtype=np.float64)
    points = X.reshape(-1, 21, 3)
    relative = points - points[:, 0:1, :]

    scale = np.linalg.norm(relative[:, 9, :2], axis=1)
    scale[scale == 0] = 1.0
    relative = relative / scale[:, None, None]

    return relative[:, :, :2].reshape(len(points), -1)
