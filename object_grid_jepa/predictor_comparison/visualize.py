"""Same-view ground truth versus three separately fitted decoder reconstructions."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ..student_readout.visualize import _surface,display_bounds


def render_comparison(truth,meshes,camera,output,key,label):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    bounds=display_bounds(truth,*[meshes[mode][arm] for mode in ['full','partial'] for arm in ['jepa','random','predictor']])
    eye=camera['T_world_from_camera'][:3,3]
    azimuth=np.degrees(np.arctan2(eye[1],eye[0]));elevation=np.degrees(np.arctan2(eye[2],np.linalg.norm(eye[:2])))
    paths={}
    for mode in ['full','partial']:
        fig=plt.figure(figsize=(19,10));fig.subplots_adjust(left=.03,right=.96,bottom=.07,top=.85,wspace=.16,hspace=.28)
        axes=[fig.add_subplot(2,4,i+1,projection='3d') for i in range(8)]
        for row in range(2):
            for col,(mesh,color) in enumerate([(truth,'lightsteelblue'),(meshes[mode]['jepa'],'darkorange'),(meshes[mode]['random'],'mediumpurple'),(meshes[mode]['predictor'],'seagreen')]):
                axis=axes[row*4+col];_surface(axis,mesh,color)
                title=['Ground truth','JEPA encoder + fitted decoder','Random encoder + fitted decoder','JEPA encoder + predictor + decoder'][col]
                axis.set(title=title+(' — front' if row==0 else ' — back'),xlabel='x (mm)',ylabel='y (mm)',zlabel='z (mm)',
                         xlim=bounds[:,0],ylim=bounds[:,1],zlim=bounds[:,2])
                axis.tick_params(labelsize=7,pad=0)
                for a in [axis.xaxis,axis.yaxis,axis.zaxis]:a.label.set_size(8)
                axis.set_box_aspect((1,1,1));axis.view_init(elev=elevation,azim=azimuth+row*180)
        fig.suptitle(f'{label} | Input: {mode.upper()} cloud\nAll JEPA paths frozen; all decoders trained on full-cloud features\nOnly the random encoder is untrained. Front/back rotate the same mesh.',fontsize=12,y=.98)
        target=output/f'{key}_{mode}.png';temporary=target.with_suffix('.tmp');fig.savefig(temporary,format='png',dpi=130)
        plt.close(fig);temporary.replace(target);paths[mode]=target
    return paths
