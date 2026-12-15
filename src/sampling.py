import numpy as np
from scipy.ndimage import binary_erosion
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def mask_boundary_points(mask):
    """(N, 2) array of the (x, y) pixels on the inner boundary of a binary mask (mask pixels on the
    image border count as boundary)."""
    mask = np.asarray(mask) > 0
    return np.argwhere(mask & ~binary_erosion(mask, border_value=0))[:, ::-1]


def furthest_points(candidates, seeds, num_points):
    """Greedy farthest-point sampling: `num_points` (x, y) points picked one by one from
    `candidates` (N, 2), each the farthest from the nearest of the `seeds` (M, 2) and the points
    already picked. Deterministic (the first candidate wins ties). Fewer points are returned if
    there are fewer candidates."""
    candidates = np.asarray(candidates, dtype=np.float64).reshape(-1, 2)
    seeds = np.asarray(seeds, dtype=np.float64).reshape(-1, 2)
    if len(seeds):
        min_dist = np.linalg.norm(candidates[:, None] - seeds[None], axis=2).min(axis=1)
    else:
        min_dist = np.full(len(candidates), np.inf)
    picked = []
    while len(picked) < min(num_points, len(candidates)):
        idx = int(np.argmax(min_dist))
        picked.append(candidates[idx])
        np.minimum(min_dist, np.linalg.norm(candidates - candidates[idx], axis=1), out=min_dist)
    return np.asarray(picked).reshape(-1, 2)


def grow_along_boundary(xy, seeds, length):
    """Indices of the pixels of the boundary `xy` (N, 2) within `length` pixels of the `seeds`
    (indices into `xy`), measured along the boundary (steps between 8-connected pixels, so a diagonal
    step counts sqrt(2)) and not in a straight line, which would jump across thin or concave
    lesions. The seeds are included."""
    xy = np.asarray(xy, dtype=np.float64)
    pairs = cKDTree(xy).query_pairs(np.sqrt(2) + 1e-6, output_type="ndarray")
    weights = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
    graph = coo_matrix((weights, (pairs[:, 0], pairs[:, 1])), shape=(len(xy), len(xy)))
    dist = dijkstra(graph, directed=False, indices=seeds, limit=length, min_only=True)
    return np.flatnonzero(np.isfinite(dist))
