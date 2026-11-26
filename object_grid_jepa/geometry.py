"""Metric geometry, first-hit cameras, and fixed addresses (NumPy/Trimesh only)."""
import numpy as np


def grid_centers(grid):
    index=np.stack(np.meshgrid(*([np.arange(grid.size)]*3),indexing='ij'),axis=-1).reshape(-1,3)
    return grid.lower+(index+.5)*grid.width


def cell_ids(xyz,grid):
    xyz=np.asarray(xyz)
    valid=np.isfinite(xyz).all(axis=-1)&(xyz>=grid.lower).all(axis=-1)&(xyz<=grid.upper).all(axis=-1)
    safe=np.where(np.isfinite(xyz),xyz,grid.lower)
    ijk=np.clip(np.floor((safe-grid.lower)/grid.width),0,grid.size-1).astype(np.int64)
    ids=(ijk[...,0]*grid.size+ijk[...,1])*grid.size+ijk[...,2]
    return np.where(valid,ids,-1)


def sample_surface(mesh,count,seed=0):
    tri=np.asarray(mesh.triangles)
    area=np.asarray(mesh.area_faces)
    if not np.isfinite(area).all() or area.sum()<=0:
        raise ValueError('Mesh has no finite surface area')
    rng=np.random.default_rng(seed)
    t=tri[rng.choice(len(tri),count,p=area/area.sum())]
    a,b=rng.random((2,count));a=np.sqrt(a)
    return ((1-a[:,None])*t[:,0]+(a*(1-b))[:,None]*t[:,1]+(a*b)[:,None]*t[:,2]).astype(np.float32)


def camera(azimuth,elevation,size=128,radius=.35):
    az,el=np.deg2rad([azimuth,elevation])
    origin=radius*np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
    forward=-origin/np.linalg.norm(origin)
    right=np.cross(forward,[0.,0.,1.]);right/=np.linalg.norm(right)
    down=-np.cross(right,forward)
    transform=np.eye(4);transform[:3,:3]=np.column_stack([right,down,forward]);transform[:3,3]=origin
    focal=size/2/np.tan(np.deg2rad(30))
    K=np.array([[focal,0,(size-1)/2],[0,focal,(size-1)/2],[0,0,1.]])
    return dict(K=K,T_world_from_camera=transform,T_camera_from_world=np.linalg.inv(transform),size=size,near=.05,far=1.)


def first_ranges(mesh,origins,directions,chunk=4096):
    """Nearest positive double-sided triangle hit; NaN for a miss."""
    from trimesh.ray.ray_triangle import RayMeshIntersector
    intersector=RayMeshIntersector(mesh)
    result=np.full(len(directions),np.nan)
    for start in range(0,len(directions),chunk):
        stop=start+chunk
        loc,rays,_=intersector.intersects_location(origins[start:stop],directions[start:stop],multiple_hits=False)
        if len(rays):
            lengths=np.linalg.norm(loc-origins[start:stop][rays],axis=1)
            result[start+rays]=lengths
    return result


def render_depth(mesh,cam):
    size=cam['size'];v,u=np.indices((size,size));K=cam['K']
    rays=np.stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)],axis=-1).reshape(-1,3)
    ray_norm=np.linalg.norm(rays,axis=1)
    world=(rays/ray_norm[:,None])@cam['T_world_from_camera'][:3,:3].T
    origin=cam['T_world_from_camera'][:3,3]
    distance=first_ranges(mesh,np.broadcast_to(origin,world.shape),world)
    depth=(distance/ray_norm).reshape(size,size)
    depth[(depth<cam['near'])|(depth>cam['far'])]=np.nan
    return depth.astype(np.float32)


def backproject(depth,cam):
    v,u=np.indices(depth.shape);K=cam['K'];valid=np.isfinite(depth)&(depth>0)
    local=np.stack([(u-K[0,2])*depth/K[0,0],(v-K[1,2])*depth/K[1,1],depth],axis=-1)[valid]
    matrix=cam['T_world_from_camera']
    return (local@matrix[:3,:3].T+matrix[:3,3]).astype(np.float32)


def visibility_centers(xyz,depth,cam,epsilon=.002):
    """0 unknown/invalid/outside, 1 ray-free center, 2 near hit, 3 behind hit."""
    T=cam['T_camera_from_world'];local=np.asarray(xyz)@T[:3,:3].T+T[:3,3]
    K=cam['K'];z=local[:,2]
    with np.errstate(divide='ignore',invalid='ignore'):
        uv=(local@K.T)[:,:2]/z[:,None]
    valid=(z>0)&np.isfinite(uv).all(axis=1)&(uv[:,0]>=0)&(uv[:,0]<=depth.shape[1]-1)&(uv[:,1]>=0)&(uv[:,1]<=depth.shape[0]-1)
    ids=np.flatnonzero(valid);pixels=np.rint(uv[ids]).astype(int)
    d=depth[pixels[:,1],pixels[:,0]];delta=z[ids]-d
    result=np.zeros(len(xyz),dtype=np.int8)
    good=np.isfinite(d)&(d>0)
    result[ids[good]]=np.where(delta[good]<-epsilon,1,np.where(delta[good]>epsilon,3,2))
    return result


def surface_visibility(mesh,points,cam,tolerance=.0005):
    origin=cam['T_world_from_camera'][:3,3]
    vector=points-origin;distance=np.linalg.norm(vector,axis=1)
    hits=first_ranges(mesh,np.broadcast_to(origin,points.shape),vector/distance[:,None])
    return np.isfinite(hits)&(np.abs(hits-distance)<=tolerance)


def visibility_groups(ids,visible,cells):
    """0 no-sample, 1 fully-visible, 2 fully-hidden, 3 mixed (disjoint)."""
    total=np.bincount(ids,minlength=cells);seen=np.bincount(ids,weights=visible,minlength=cells)
    result=np.zeros(cells,dtype=np.int8)
    result[(total>0)&(seen==total)]=1
    result[(total>0)&(seen==0)]=2
    result[(seen>0)&(seen<total)]=3
    return result
