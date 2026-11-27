"""Paired front/back surface views with legible, sparsely sampled overlays."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection,Line3DCollection
import numpy as np

from ..geometry import sample_surface


def display_bounds(truth,*meshes):
    vertices=[truth.vertices]+[m.vertices for m in meshes if len(m.faces)]
    vertices=np.concatenate(vertices);middle=(vertices.max(0)+vertices.min(0))/2
    half=max(float(np.ptp(vertices,axis=0).max())*.62,.015)
    return np.stack([middle-half,middle+half])*1000


def _surface(axis,mesh,color):
    if len(mesh.faces):axis.add_collection3d(Poly3DCollection(mesh.triangles*1000,facecolors=color,edgecolor='none',shade=True))
    else:axis.text2D(.1,.5,'No reconstructed surface',transform=axis.transAxes,color='crimson')


def _overlay(axis,truth,reconstructed):
    # Show actual feature edges; omit coplanar triangulation diagonals.
    angles=truth.face_adjacency_angles
    edges=truth.face_adjacency_edges[angles>np.radians(1)]
    if len(edges):axis.add_collection3d(Line3DCollection(truth.vertices[edges]*1000,colors='royalblue',linewidths=.65,alpha=.8))
    if len(reconstructed.faces):
        points=sample_surface(reconstructed,1800,19)
        axis.scatter(*(points.T*1000),s=2.5,c='darkorange',alpha=.28,depthshade=False)
    else:axis.text2D(.1,.5,'No reconstructed surface',transform=axis.transAxes,color='crimson')


def render_comparisons(truth,full_cloud,partial,full_mesh,partial_mesh,camera,output,key,label):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    eye=camera['T_world_from_camera'][:3,3]
    azimuth=np.degrees(np.arctan2(eye[1],eye[0]));elevation=np.degrees(np.arctan2(eye[2],np.linalg.norm(eye[:2])))
    bounds=display_bounds(truth,full_mesh,partial_mesh);paths={}
    for mode,cloud,mesh in [('student_full',full_cloud,full_mesh),('student_partial',partial,partial_mesh)]:
        fig=plt.figure(figsize=(14,10));fig.subplots_adjust(left=.03,right=.96,bottom=.07,top=.86,wspace=.16,hspace=.28)
        axes=[fig.add_subplot(2,3,i+1,projection='3d') for i in range(6)]
        cloud=cloud[np.linspace(0,len(cloud)-1,min(len(cloud),2048),dtype=int)]
        axes[0].scatter(*(cloud.T*1000),s=2,c='teal',alpha=.7,depthshade=False)
        _surface(axes[1],mesh,'darkorange');_overlay(axes[2],truth,mesh)
        _surface(axes[3],truth,'lightsteelblue');_surface(axes[4],mesh,'darkorange');_overlay(axes[5],truth,mesh)
        titles=['Input cloud — front','Reconstruction — front','Overlay — front',
                'Ground truth — back','Reconstruction — back','Overlay — back']
        for i,axis in enumerate(axes):
            axis.set(title=titles[i],xlabel='x (mm)',ylabel='y (mm)',zlabel='z (mm)',
                     xlim=bounds[:,0],ylim=bounds[:,1],zlim=bounds[:,2])
            axis.tick_params(labelsize=7,pad=0);axis.xaxis.label.set_size(8);axis.yaxis.label.set_size(8);axis.zaxis.label.set_size(8)
            axis.set_box_aspect((1,1,1));axis.view_init(elev=elevation,azim=azimuth+(180 if i>=3 else 0))
        description='FULL object cloud' if mode=='student_full' else 'CAMERA PARTIAL cloud; no predictor'
        fig.suptitle(f'{label} | Frozen student encoder + same full-cloud-trained decoder\nInput: {description}',fontsize=13,y=.98)
        fig.legend(handles=[Line2D([0],[0],color='royalblue',label='Ground-truth surface edges'),
                            Line2D([0],[0],marker='.',linestyle='none',color='darkorange',label='Reconstructed surface samples')],
                   loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,frameon=False)
        target=output/f'{key}_{mode}.png';temporary=target.with_suffix('.tmp')
        fig.savefig(temporary,format='png',dpi=130);plt.close(fig);temporary.replace(target);paths[mode]=target
    return paths
