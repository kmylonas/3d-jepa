"""Render three small CPU examples before generating any training dataset."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm

from .config import DataConfig,GridConfig
from .data import atomic_json,atomic_npz,make_manifest,make_mesh
from .geometry import camera,render_depth,backproject,sample_surface,grid_centers,cell_ids,visibility_centers,surface_visibility,visibility_groups


def make_preview(output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    manifest=make_manifest(DataConfig(per_family=3));grid=GridConfig();centers=grid_centers(grid)
    fig=plt.figure(figsize=(13,12),layout='constrained');summary=[]
    for row,family in enumerate(['box','can','bottle']):
        obj=next(o for o in manifest['objects'] if o['family']==family)
        mesh=make_mesh(obj);full=sample_surface(mesh,8192,obj['sample_seed'])
        cam=camera(45,35);depth=render_depth(mesh,cam);partial=backproject(depth,cam)
        visible=surface_visibility(mesh,full,cam)
        groups=visibility_groups(cell_ids(full,grid),visible,grid.cells)
        for column,(points,title) in enumerate([(full,'Complete mesh surface'),(partial,'One camera: visible surface')]):
            ax=fig.add_subplot(3,3,row*3+column+1,projection='3d')
            chosen=np.arange(0,len(points),max(1,len(points)//3500))
            ax.scatter(*((points[chosen]*1000).T),s=1.1,c=points[chosen,2],cmap='viridis',alpha=.75)
            ax.view_init(35,45);ax.set(xlim=(-80,80),ylim=(-80,80),zlim=(-80,80),
                xlabel='x (mm)',ylabel='y (mm)',zlabel='z (mm)',title=f'{family}: {title}\n{len(points):,} points')
            ax.set_box_aspect((1,1,1));ax.set_xticks([-80,0,80]);ax.set_yticks([-80,0,80]);ax.set_zticks([-80,0,80])
        ax=fig.add_subplot(3,3,row*3+3)
        image=ax.imshow(depth*1000,cmap='magma',vmin=250,vmax=450)
        ax.set(title=f'{family}: calibrated Z-depth',xlabel='pixel u',ylabel='pixel v')
        fig.colorbar(image,ax=ax,shrink=.7,label='mm')
        labels=visibility_centers(centers,depth,cam)
        atomic_npz(output/(family+'_example.npz'),full=full,partial=partial,depth_m=depth,K=cam['K'],
                   T_world_from_camera=cam['T_world_from_camera'],T_camera_from_world=cam['T_camera_from_world'],
                   grid_centers=centers,center_visibility=labels,surface_groups=groups)
        dense=sample_surface(mesh,32768,obj['sample_seed']+1)
        cells=set(cell_ids(full,grid));dense_cells=set(cell_ids(dense,grid))
        summary.append(dict(family=family,shape_id=obj['id'],params=obj['params'],full_points=len(full),
                            partial_points=len(partial),coverage_fraction=len(cells&dense_cells)/len(dense_cells),
                            fully_hidden_cells=int((groups==2).sum()),mixed_cells=int((groups==3).sum())))
        if row==2:
            visibility_fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
            axes[0].imshow(depth*1000,cmap='magma');axes[0].set(title='Bottle depth: one camera',xlabel='u',ylabel='v')
            palette=ListedColormap(['#8b929a','#d7e6f5','#e8ba4c','#bb607a'])
            slice_values=labels.reshape((16,)*3)[:,8,:].T
            im=axes[1].imshow(slice_values,origin='lower',extent=[-80,80,-80,80],cmap=palette,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4))
            axes[1].set(title='Grid-center visibility: y=5 mm slice',xlabel='world x (mm)',ylabel='world z (mm)')
            colorbar=visibility_fig.colorbar(im,ax=axes[1],ticks=[0,1,2,3])
            colorbar.ax.set_yticklabels(['Unknown','Ray-free center','Near surface','Occluded center'])
            visibility_fig.savefig(output/'visibility_example.png',dpi=160);plt.close(visibility_fig)
    fig.suptitle('Procedural objects: complete geometry versus one calibrated camera',fontsize=16)
    fig.savefig(output/'object_examples.png',dpi=150);plt.close(fig)
    atomic_json(output/'preview_audit.json',dict(grid=dict(size=16,width_m=.01),objects=summary,trained=False))
    print(json.dumps(summary,indent=2));return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('object_grid_jepa/outputs'))
    make_preview(p.parse_args().output)


if __name__=='__main__':main()
