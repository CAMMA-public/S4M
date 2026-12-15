import numpy as np
from src.masks import largest_contour
from src.polygons import polygon_from_delin, rasterize_polygon


def fitzgibbon_ellipsoid_fitting(x, y):
    """
    Calculates shape features of a lesion by fitting an ellipse to its delineation.
    It fits an ellipse to the lesion delineation using the Fitzgibbon method.

    Parameters
    ----------
    data4d : dict
        A dictionary containing the 4D image data and voxel size.
        It should have a key "voxel_size_mm" representing the size of a voxel in millimeters.
    lesion_delin_dict : dict
        A dictionary containing the x and y coordinates of the lesion delineation.
        It should have keys "x" and "y", each containing a numpy array of coordinates.

    Returns
    -------
    shape_feature_dict : dict
        A dictionary containing the calculated shape features of the lesion.
        The dictionary includes the following keys:
            - "h_mm": Height of the ellipse in millimeters.
            - "w_mm": Width of the ellipse in millimeters.
            - "d_mm": Depth of the ellipse center in millimeters.
            - "angle_deg": Angle of rotation of the ellipse in degrees.
            - "ellips_area_mm2": Area of the ellipse in square millimeters.
    """

    def fit_ellipse(x, y):
        """Direct least-squares ellipse fit (numerically stable Halir-Flusser variant).

        The points are centered and scaled first, so the conic is returned in the normalized
        coordinates, together with the (x, y) mean and the scale used.
        """
        center = np.array([x.mean(), y.mean()])
        scale = np.concatenate([x - center[0], y - center[1]]).std()
        u = ((x - center[0]) / scale).reshape(-1, 1)
        v = ((y - center[1]) / scale).reshape(-1, 1)

        # quadratic and linear parts of the design matrix
        D1 = np.hstack((u * u, u * v, v * v))
        D2 = np.hstack((u, v, np.ones_like(u)))
        S1 = D1.T @ D1
        S2 = D1.T @ D2
        S3 = D2.T @ D2

        # eliminate the linear part, then solve the reduced 3x3 problem
        T = -np.linalg.solve(S3, S2.T)
        M = S1 + S2 @ T
        # inverse of the constraint matrix 4ac - b^2 = 1
        M = np.array([M[2] / 2, -M[1], M[0] / 2])

        E, V = np.linalg.eig(M)
        # the ellipse is the eigenvector satisfying 4ac - b^2 > 0
        cond = 4 * V[0] * V[2] - V[1] ** 2
        a1 = V[:, np.argmax(cond.real)].real
        a = np.concatenate([a1, T @ a1])

        return a, center, scale

    def ellipsis_center(p):
        a, b, c, d, e, _ = p

        denom = b**2 - 4 * a * c
        x_num = 2 * c * d - b * e
        x_center = x_num / denom
        y_num = 2 * a * e - b * d
        y_center = y_num / denom

        return x_center, y_center

    def ellipsis_angle_of_rotation(p):
        a, b, c, *_ = p

        return 0.5 * np.arctan2(-b, (c - a))

    def ellipsis_axis_lengths(p):
        a, b, c, d, e, f = p

        det = b**2 - 4 * a * c
        # the constant part of the numerator
        num_cst = 2 * (a * e**2 + c * d**2 - b * d * e + det * f)
        num_a = num_cst * ((a + c) + np.sqrt((a - c) ** 2 + b**2))
        num_b = num_cst * ((a + c) - np.sqrt((a - c) ** 2 + b**2))

        semi_major_axis = -np.sqrt(num_a) / det
        semi_minor_axis = -np.sqrt(num_b) / det

        # ensure semi_major_axis is the larger one
        if semi_minor_axis > semi_major_axis:
            semi_major_axis, semi_minor_axis = semi_minor_axis, semi_major_axis

        return semi_major_axis, semi_minor_axis

    ellipsis_params, center, scale = fit_ellipse(x, y)

    # axes and center are computed in normalized coordinates, then mapped back to the input ones
    semi_major_axis, semi_minor_axis = (
        scale * ax for ax in ellipsis_axis_lengths(ellipsis_params)
    )
    shape_feature_dict = {
        "h": 2 * semi_minor_axis,
        "w": 2 * semi_major_axis,
        "x": scale * ellipsis_center(ellipsis_params)[0] + center[0],
        "d": scale * ellipsis_center(ellipsis_params)[1] + center[1],
        "angle_deg": np.degrees(ellipsis_angle_of_rotation(ellipsis_params)),
        "ellips_area": np.pi * semi_major_axis * semi_minor_axis,
    }

    return shape_feature_dict


def entropy(pdf):
    """Compute the entropy of a probability distribution function."""
    pdf = pdf[pdf > 0]
    return -np.sum(pdf * np.log2(pdf))


def delineation_entropy(lesion_delineation, pixel_size_mm=1):
    """Entropy of the histogram of the distances (mm) from the (N, 2) delineation points to
    their center of mass."""
    lesion_com = lesion_delineation.mean(axis=0)
    dist_to_com = np.linalg.norm(lesion_delineation - lesion_com.reshape(1, -1), axis=1)
    dist_to_com_mm = dist_to_com * pixel_size_mm
    bin_heights, _ = np.histogram(
        dist_to_com_mm,
        bins=np.arange(26),
        density=True,
    )
    return entropy(bin_heights)


def compute_lesion_shape_features(
    lesion_mask: np.ndarray[tuple[int], np.dtype[np.bool_]],
    pixel_size_mm: float = 1,
):
    shape_feature_dict: dict  # makes mypy happy
    lesion_delineation = largest_contour(lesion_mask)

    shape_feature_dict = fitzgibbon_ellipsoid_fitting(*lesion_delineation.T)
    largest_lesion_mask = rasterize_polygon(
        polygon_from_delin(
            {"x": lesion_delineation.T[0], "y": lesion_delineation.T[1]}
        ),
        *lesion_mask.shape,
    )
    scaled_feature_dict = {
        "h_mm": shape_feature_dict["h"] * pixel_size_mm,
        "w_mm": shape_feature_dict["w"] * pixel_size_mm,
        "d_mm": shape_feature_dict["d"] * pixel_size_mm,
        "angle_deg": shape_feature_dict["angle_deg"],
        "ellipsis_area_mm2": shape_feature_dict["ellips_area"] * pixel_size_mm**2,
        "lesion_area_mm2": np.count_nonzero(largest_lesion_mask) * pixel_size_mm**2,
    }

    scaled_feature_dict["entropy"] = delineation_entropy(
        lesion_delineation, pixel_size_mm
    )

    return scaled_feature_dict
