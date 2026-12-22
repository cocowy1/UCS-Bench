import numpy as np
import pytest

from tools.evaluate_fisheye import bearings, residuals


@pytest.mark.parametrize("model", ["equidistant", "pinhole"])
def test_projection_roundtrip_and_held_out_geometry(model):
    def project(xyz):
        r = np.linalg.norm(xyz[:,:2],axis=1)
        half = np.pi/3
        ratio = (np.arctan2(r,xyz[:,2])/half if model == "equidistant"
                 else r/xyz[:,2]/np.tan(half))
        return xyz[:,:2]*(ratio/r)[:,None]

    points = np.random.default_rng(42).uniform([-2,-2,2], [2,2,6], (200,3))
    xy = project(points)
    assert np.allclose(bearings(xy,model,120), points/np.linalg.norm(points,axis=1)[:,None])
    other = project(points + [.25,.1,0])*256+255.5
    other[1::4,1] += 20
    errors = residuals(xy*256+255.5,other,model,120)
    assert np.median(errors[1::2]) < .01
    assert np.median(errors[::2]) > 3
