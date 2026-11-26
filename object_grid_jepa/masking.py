"""Contiguous masks selected on training references; fixed queries never depend on them."""
import numpy as np


def block_mask(surface,grid,rng,attempts=64):
    occupied=np.flatnonzero(surface)
    if len(occupied)<5:return None
    for _ in range(attempts):
        mask=np.zeros((grid.size,)*3,bool)
        for _ in range(int(rng.integers(1,4))):
            center=np.array(np.unravel_index(int(rng.choice(occupied)),(grid.size,)*3))
            sides=rng.integers(2,min(8,grid.size)+1,3)
            lower=np.clip(center-sides//2,0,grid.size-sides)
            mask[tuple(slice(int(a),int(a+b)) for a,b in zip(lower,sides))]=True
        mask=mask.reshape(-1);hidden=surface[mask].sum()
        if .3<=hidden/len(occupied)<=.7 and len(occupied)-hidden>=4:return mask
    return None
