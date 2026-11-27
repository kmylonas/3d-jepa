"""Fixed, matched-frame surface comparisons; never choose examples by quality."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from ..geometry import sample_surface, surface_visibility
from .geometry import mesh_distances


def _surface(axis,mesh,color,alpha=1):
    if len(mesh.faces):
        axis.add_collection3d(Poly3DCollection(mesh.triangles*1000,facecolor=color,edgecolor='none',alpha=alpha))
    else:axis.text2D(.1,.5,'No reconstructed surface',transform=axis.transAxes,color='crimson')


def render_comparison(truth,partial,teacher,predicted,camera,path,grid,label):
    figure=plt.figure(figsize=(15,10),layout='constrained')
    axes=[figure.add_subplot(2,3,i+1,projection='3d') for i in range(6)]
    eye=camera['T_world_from_camera'][:3,3]
    azimuth=np.degrees(np.arctan2(eye[1],eye[0]));elevation=np.degrees(np.arctan2(eye[2],np.linalg.norm(eye[:2])))
    titles=['Full ground-truth surface','Observed camera partial','Teacher reference (full-cloud features)',
            'Predicted surface — back view','Overlay — back view','Surface error — back view (mm)']
    _surface(axes[0],truth,'lightsteelblue')
    axes[1].scatter(*(partial.T*1000),s=3,c='teal',alpha=.8)
    _surface(axes[2],teacher,'mediumpurple')
    _surface(axes[3],predicted,'darkorange')
    _surface(axes[4],truth,'steelblue',.25);_surface(axes[4],predicted,'darkorange',.65)
    if len(predicted.faces):
        points=sample_surface(predicted,2048,19);distance=mesh_distances(truth,points)*1000
        artist=axes[5].scatter(*(points.T*1000),s=3,c=distance,cmap='magma',vmin=0,vmax=max(2,float(np.quantile(distance,.95))))
        figure.colorbar(artist,ax=axes[5],shrink=.6,label='distance to true surface (mm)')
    else:axes[5].text2D(.1,.5,'No surface: see failure penalty',transform=axes[5].transAxes)
    # Gold points identify true surface invisible to the input camera.
    reference=sample_surface(truth,1024,17);hidden=~surface_visibility(truth,reference,camera)
    axes[4].scatter(*(reference[hidden].T*1000),s=2,c='gold',alpha=.5)
    for i,axis in enumerate(axes):
        axis.set(title=titles[i],xlabel='x (mm)',ylabel='y (mm)',zlabel='z (mm)',
                 xlim=(grid.lower*1000,grid.upper*1000),ylim=(grid.lower*1000,grid.upper*1000),zlim=(grid.lower*1000,grid.upper*1000))
        axis.set_box_aspect((1,1,1));axis.view_init(elev=elevation,azim=azimuth+(180 if i>=3 else 0))
    figure.suptitle(f'{label}: blue = truth; orange = prediction; gold = hidden truth. Same coordinates and scale.',fontsize=13)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);figure.savefig(path,dpi=130);plt.close(figure)
    return path
