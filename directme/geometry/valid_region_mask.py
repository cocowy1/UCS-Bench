"""Detect RGB padding and corner captions and exclude it from map geometry without cropping."""
import base64
import zlib
from dataclasses import replace

import numpy as np


def _aperture(image):
    """Find a central field surrounded by black corners, ignoring detached captions."""
    import cv2

    h, w = image.shape[:2]
    if min(h, w) < 32:
        return None
    side = min(h, w) // 8
    corners = [image[y:y+side, x:x+side, :3] for y in (0, h-side) for x in (0, w-side)]
    if sum((c.max(axis=2) < 16).mean() > .68 for c in corners) < 3:
        return None
    scale = min(1., 512 / max(h, w))
    small = cv2.resize(image[:, :, :3], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    H, W = small.shape[:2]
    fg = (small.max(axis=2) >= 12).astype(np.uint8)
    # Break narrow text strokes, then bridge local shadows along the rim.
    r = max(1, round(min(H, W)*.009))
    def kernel(k):
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel(r))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel(3*r))
    contours = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours:
        return None
    rim = max(contours, key=cv2.contourArea)
    if not .27 < cv2.contourArea(rim)/(H*W) < .94 or cv2.pointPolygonTest(rim, (W/2, H/2), False) < 0:
        return None
    # Prefer an ellipse only when the measured outline supports it.
    field = np.zeros_like(fg)
    cv2.drawContours(field, [rim], -1, 1, -1)
    # Ignore short inward notches caused by dark objects touching the edge.
    ellipse = cv2.fitEllipse(rim)
    for tolerance in (.10, .05, .025):
        (cx, cy), (a, b), angle = ellipse
        if min(a,b) < 1:
            return None
        rot = cv2.getRotationMatrix2D((0,0), angle, 1)[:, :2]
        norm = ((rim[:,0] - [cx,cy]) @ rot.T) / [a/2,b/2]
        inliers = rim[np.abs(np.linalg.norm(norm, axis=1)-1) < tolerance]
        if len(inliers) < max(5, len(rim)*.52):
            break
        ellipse = cv2.fitEllipse(inliers)
    (cx, cy), (a, b), angle = ellipse
    if abs(cx/W-.5) < .09 and abs(cy/H-.5) < .09 and max(a,b) < 1.1*max(H,W):
        fitted = np.zeros_like(field)
        cv2.ellipse(fitted, ellipse, 1, -1)
        if np.mean(field != fitted) < .085 and len(inliers) >= .52*len(rim):
            field = fitted
    field = cv2.erode(field, kernel(max(1,r//2)), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.resize(field, (w,h), interpolation=cv2.INTER_NEAREST).astype(bool)


def _exclude_captions(image, mask):
    """Remove compact groups of high-contrast white glyphs in the corners."""
    import cv2

    h, w = mask.shape
    if min(h,w) < 64:
        return
    ch, cw = round(.14*h), round(.30*w)
    gap = max(2, round(.022*min(h,w)))
    for y in (0,h-ch):
        for x in (0,w-cw):
            patch = image[y:y+ch, x:x+cw, :3]
            region = mask[y:y+ch, x:x+cw]
            white = (patch.min(axis=2) >= 215).astype(np.uint8)
            if not white.any():
                continue
            _, labels, boxes, _ = cv2.connectedComponentsWithStats(white)
            glyphs = np.zeros_like(white)
            for i,(u,v,b,d,n) in enumerate(boxes[1:],1):
                if 3 <= d <= .08*h and 1 <= b <= .09*w and n >= 4:
                    glyphs[v:v+d, u:u+b] |= (labels[v:v+d, u:u+b] == i)
            groups = cv2.dilate(glyphs, np.ones((3, gap+1),np.uint8))
            for u,v,b,d,_ in cv2.connectedComponentsWithStats(groups)[2][1:]:
                sl = np.s_[v:v+d,u:u+b]
                if b >= 1.6*d and np.unique(labels[sl]).size >= 4 and (patch[sl].max(2)<55).mean() > .38:
                    region[sl] = False


def valid_region_mask(rgb):
    """Return a boolean RGB-grid mask. Preserve interior shadows and the original RGB grid."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] < 3 or image.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image")

    def width(rows):
        limit = int(len(rows) * .04)
        for i in range(limit + 1):
            dark = np.all(rows[i, :, :3] < 16, axis=1)
            if dark.mean() < (.95 if i == 0 else .45):
                # Leave one source pixel for the transition at a padded edge.
                return i + 1 if i else 0
        # A dark wall or dark frame has no clear transition within the strip.
        return 0

    h, w = image.shape[:2]
    cols = image.swapaxes(0, 1)
    top, bottom = width(image), width(image[::-1])
    left, right = width(cols), width(cols[::-1])
    mask = np.zeros((h, w), dtype=bool)
    mask[top:h-bottom, left:w-right] = True
    aperture = _aperture(image)
    if aperture is not None:
        mask &= aperture
    _exclude_captions(image, mask)
    return mask


def prepare_frame(frame):
    """Keep the rectangular fast path and compress nonrectangular support."""
    if frame.image is None and not frame.image_path:
        return frame
    from directme.perception.artifacts import _load_frame_rgb

    mask = valid_region_mask(_load_frame_rgb(frame))
    if mask.all() or not mask.any():
        return frame
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    rect = [int(cols[0]), int(rows[0]), int(cols[-1])+1, int(rows[-1])+1]
    meta = dict(frame.metadata, valid_region_xyxy=rect, valid_region_hw=list(mask.shape))
    if mask.sum() != (rect[2]-rect[0])*(rect[3]-rect[1]):
        meta["valid_region_bits"] = base64.b64encode(zlib.compress(np.packbits(mask).tobytes(), 1)).decode()
    return replace(frame, metadata=meta)


def region_grid(meta):
    bits = meta.get("valid_region_bits")
    if not bits:
        return None
    h, w = meta["valid_region_hw"]
    packed = np.frombuffer(zlib.decompress(base64.b64decode(bits)), np.uint8)
    return np.unpackbits(packed, count=h*w).reshape(h,w).view(bool)



def depth_mask(shape, image_to_depth, rect, image_shape, grid=None):
    """Use the same inverse pixel mapping and rounding as the colored point cloud."""
    if image_to_depth is None:
        if tuple(shape) != tuple(image_shape):
            raise ValueError("Missing RGB-to-depth transform for valid region")
        inverse = np.eye(3)
    else:
        inverse = np.linalg.inv(image_to_depth)
    v, u = np.ogrid[:shape[0], :shape[1]]
    x0, y0, x1, y1 = rect
    # Mapping backends expose an affine image-to-depth pixel transform.
    if not np.allclose(inverse[2], [0, 0, 1]):
        raise ValueError("Expected affine RGB-to-depth transform")
    x = np.rint(inverse[0, 0]*u + inverse[0, 1]*v + inverse[0, 2])
    y = np.rint(inverse[1, 0]*u + inverse[1, 1]*v + inverse[1, 2])
    valid = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    if grid is not None:
        valid[valid] = grid[y[valid].astype(int), x[valid].astype(int)]
    return valid


def mask_perception(fp):
    """Return a mapping-only copy. Zero is invalid depth throughout DirectMe."""
    meta = fp.frame.metadata
    rect = meta.get("valid_region_xyxy")
    if rect is None or fp.depth is None or fp.unmasked_depth is not None:
        return fp
    valid = depth_mask(fp.depth.shape, fp.image_to_depth, rect, meta["valid_region_hw"], region_grid(meta))
    masked = np.where(valid, fp.depth, 0)
    frame = replace(fp.frame, metadata={**meta, "masked_depth_pixels": int(valid.size-valid.sum())})
    return replace(fp, frame=frame, depth=masked, unmasked_depth=fp.depth)
