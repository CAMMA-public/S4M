from pycocotools import mask as mask_utils

def polygon_from_delin(delin):
    """Turn {"x": [...], "y": [...]} into a flat COCO polygon [x0, y0, x1, y1, ...]."""
    xs, ys = delin["x"], delin["y"]
    poly = []
    for x, y in zip(xs, ys):
        poly.append(float(x))
        poly.append(float(y))
    return poly


def rasterize_polygon(poly, height, width):
    rles = mask_utils.frPyObjects([poly], height, width)
    rle = mask_utils.merge(rles)
    return mask_utils.decode(rle).astype(bool)

