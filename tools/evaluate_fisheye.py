"""Compare central camera models on held-out matches, without changing map inputs."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from directme.geometry.valid_region_mask import valid_region_mask


def bearings(xy, model, fov):
    """Unit rays for centered pixels in units of half the image width."""
    radius = np.linalg.norm(xy, axis=1)
    half = np.deg2rad(fov/2)
    angle = radius*half if model == "equidistant" else np.arctan(radius*np.tan(half))
    scale = np.sin(angle)/np.maximum(radius, 1e-12)
    return np.column_stack((xy*scale[:, None], np.cos(angle)))


def residuals(left, right, model, fov):
    """Fit on even matches. Return first-order epipolar distances in original 512px coordinates."""
    def rays(points):
        return bearings((points-255.5)/256, model, fov)

    x, y = rays(left), rays(right)
    # Match the RANSAC threshold at the optical center (1.5 pixels).
    half = np.deg2rad(fov/2)
    threshold = 1.5*(half if model == "equidistant" else np.tan(half))/256
    uv = [v[::2,:2]/v[::2,2:] for v in (x,y)]
    cv2.setRNGSeed(123)
    E, _ = cv2.findEssentialMat(*uv, np.eye(3), method=cv2.RANSAC, prob=.999, threshold=threshold)
    if E is None or E.shape != (3,3):
        return np.full(len(left)//2, np.inf)
    nx, ny = y @ E, x @ E.T
    denom = np.zeros(len(x))
    for p, normal in ((left,nx), (right,ny)):
        for delta in np.eye(2)*.5:
            denom += np.sum((rays(p+delta)-rays(p-delta))*normal, axis=1)**2
    return (np.abs((nx*x).sum(axis=1))/np.maximum(np.sqrt(denom),1e-12))[1::2]


def features(path):
    rgb = cv2.imread(str(path))
    if rgb is None or rgb.shape[0] != rgb.shape[1]:
        raise ValueError(f"Expected a square source frame: {path}")
    mask = cv2.resize(valid_region_mask(rgb).astype(np.uint8), (512,512), interpolation=cv2.INTER_NEAREST)
    y,x = np.ogrid[:512,:512]
    mask[(x-255.5)**2+(y-255.5)**2 > (256*.94)**2] = 0
    small = cv2.resize(rgb, (512,512), interpolation=cv2.INTER_AREA)
    kp, desc = cv2.SIFT_create(nfeatures=1200).detectAndCompute(small,mask)
    return np.array([k.pt for k in kp]), desc


def pairs(folder, count):
    files = sorted(folder.glob("frame_*.png"))
    if len(files) < 2 or count < 1:
        return
    matcher = cv2.BFMatcher()
    for i in np.linspace(0,len(files)-2,min(count,len(files)-1),dtype=int):
        if int(files[i+1].stem[6:]) != int(files[i].stem[6:])+1:
            continue
        x,a = features(files[i])
        y,b = features(files[i+1])
        if min(len(x),len(y)) < 40:
            continue
        def matches(u,v):
            return {(m.queryIdx,m.trainIdx) for m,n in matcher.knnMatch(u,v,k=2)
                    if m.distance < .75*n.distance}
        mutual = sorted(matches(a,b) & {(j,k) for k,j in matches(b,a)})
        # SIFT can assign multiple orientations to the same location.
        unique = list(dict.fromkeys((*x[j],*y[k]) for j,k in mutual))
        if len(unique) >= 40:
            points = np.random.default_rng(123).permutation(unique)
            yield files[i].stem, points[:,:2], points[:,2:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for folder in args.folders:
        samples = list(pairs(folder,args.pairs))
        if not samples:
            raise ValueError(f"No usable pairs in {folder}")
        result = dict(video=folder.name, frames=[s for s,_,_ in samples], models={})
        for model in ("pinhole", "equidistant"):
            for fov in (80,100,120,140,160,170):
                errors = [residuals(x,y,model,fov) for _,x,y in samples]
                e = np.concatenate(errors)
                result["models"][f"{model}_{fov}"] = dict(
                    held_out=len(e), median_px=float(np.median(e)) if np.isfinite(np.median(e)) else None, within_2px=float(np.mean(e<=2)),
                    pair_medians=[round(float(np.median(v)),4) if np.isfinite(np.median(v)) else None for v in errors])
        print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
