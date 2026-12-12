"""Image preparation and visible contours (preserves v0.2 border removal)."""
import math
from pathlib import Path
import cv2
import numpy as np
from shapely.geometry import LineString
from .config import INPUT_DIR, MASK_WIDTH, MASK_HEIGHT, CONTOUR_SIMPLIFY, MIN_CONTOUR_AREA, MIN_OPEN_LENGTH

DEFAULT_IMAGE = INPUT_DIR / "test_star.png"


def create_demo_image():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    if DEFAULT_IMAGE.exists():
        return
    image = np.zeros((MASK_HEIGHT, MASK_WIDTH), dtype=np.uint8)
    points = []
    for i in range(10):
        angle = -math.pi / 2 + i * math.pi / 5
        radius = 135 if i % 2 == 0 else 65
        points.append([int(MASK_WIDTH/2+radius*math.cos(angle)), int(MASK_HEIGHT/2+radius*math.sin(angle))])
    cv2.fillPoly(image, [np.asarray(points, dtype=np.int32)], 255)
    if not cv2.imwrite(str(DEFAULT_IMAGE), image):
        raise RuntimeError("Cannot save demo image")


def load_mask(image_path, invert=False):
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError("Cannot read input image")
    if invert:
        image = 255-image
    h, w = image.shape
    scale = min(MASK_WIDTH/w, MASK_HEIGHT/h)
    nw, nh = max(1, int(w*scale)), max(1, int(h*scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((MASK_HEIGHT, MASK_WIDTH), dtype=np.uint8)
    x, y = (MASK_WIDTH-nw)//2, (MASK_HEIGHT-nh)//2
    canvas[y:y+nh, x:x+nw] = resized
    return canvas >= 128


def content_rectangle(image_path, mask_shape):
    """Recover the active image rectangle, excluding load_mask's padding."""
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8),
                         cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Cannot read input image: {image_path}")
    height, width = image.shape
    mask_height, mask_width = mask_shape
    scale = min(mask_width / width, mask_height / height)
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    x = (mask_width - new_width) // 2
    y = (mask_height - new_height) // 2
    return x, y, new_width, new_height


def split_frame_border(points, width, height):
    """Split a closed pixel contour at edges along the true image perimeter."""
    if len(points) < 2:
        return [], 0
    next_points = np.roll(points, -1, axis=0)
    x, y = points.T
    nx_, ny_ = next_points.T
    border = (((x == 0) & (nx_ == 0)) |
              ((x == width - 1) & (nx_ == width - 1)) |
              ((y == 0) & (ny_ == 0)) |
              ((y == height - 1) & (ny_ == height - 1)))
    if not border.any():
        return [(points, True)], 0

    # Start immediately after a removed edge, so a visible run never wraps
    # around the arbitrary starting point chosen by OpenCV.
    start = (int(np.flatnonzero(border)[0]) + 1) % len(points)
    current = [points[start]]
    runs = []
    for offset in range(len(points)):
        i = (start + offset) % len(points)
        j = (i + 1) % len(points)
        if border[i]:
            if len(current) >= 2:
                runs.append((np.asarray(current), False))
            current = [points[j]]
        else:
            current.append(points[j])
    if len(current) >= 2:
        runs.append((np.asarray(current), False))
    return runs, int(border.sum())


def extract_visible_contours(mask, rectangle):
    """Return (pixel path, is_closed) pairs; ignore image and padding borders."""
    x, y, width, height = rectangle
    if width < 2 or height < 2:
        return [], 0
    binary = mask[y:y + height, x:x + width].astype(np.uint8) * 255
    if not binary.any() or (binary == 255).all():
        return [], 0
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    paths = []
    removed = 0
    for contour in contours:
        points = contour.reshape(-1, 2)
        runs, count = split_frame_border(points, width, height)
        removed += count
        for run, closed in runs:
            cv_path = run.reshape(-1, 1, 2).astype(np.int32)
            if closed:
                if cv2.contourArea(cv_path) < MIN_CONTOUR_AREA:
                    continue
            elif cv2.arcLength(cv_path, False) < MIN_OPEN_LENGTH:
                continue
            simplified = cv2.approxPolyDP(cv_path, CONTOUR_SIMPLIFY, closed)
            result = simplified.reshape(-1, 2)
            if len(result) < (3 if closed else 2):
                continue
            # Restore the offset within the full padded mask.
            paths.append((result + np.array([x, y]), closed))
    return paths, removed


def visible_path_to_world(contour, closed, bounds, mask_shape):
    left, right, bottom, top = bounds
    h, w = mask_shape
    x = left + (contour[:,0]+0.5)/w*(right-left)
    y = top - (contour[:,1]+0.5)/h*(top-bottom)
    points = np.column_stack((x,y))
    return np.vstack((points, points[0])) if closed else points


def resample_contour(points, spacing_m):
    if spacing_m <= 0:
        raise ValueError("spacing must be positive")
    result = [points[0]]
    for start, end in zip(points, points[1:]):
        count = max(1, math.ceil(np.linalg.norm(end-start)/spacing_m))
        for i in range(1, count+1):
            result.append(start+(end-start)*(i/count))
    return np.asarray(result)


def clip_to_boundary(points, closed, boundary):
    """Retain original contour pieces, never create an administrative border line."""
    if boundary is None:
        return [(points,closed)]
    line = LineString(points)
    if boundary.covers(line):
        return [(points,closed)]
    def lines(geometry):
        if geometry.geom_type == "LineString":
            if not geometry.is_empty and geometry.length > 0:
                yield geometry
        elif hasattr(geometry, "geoms"):
            for part in geometry.geoms:
                yield from lines(part)
    return [(np.asarray(part.coords),bool(part.is_closed)) for part in lines(line.intersection(boundary))]


def read_paths(image_path, bounds, boundary=None, invert=False):
    mask = load_mask(image_path, invert=invert)
    rectangle = content_rectangle(image_path, mask.shape)
    contours, removed = extract_visible_contours(mask, rectangle)
    paths = []
    for contour,closed in contours:
        points = visible_path_to_world(contour,closed,bounds,mask.shape)
        paths.extend(clip_to_boundary(points,closed,boundary))
    return paths,len(contours),removed
