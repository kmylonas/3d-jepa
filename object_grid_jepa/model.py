"""Point-cell tokenizer, small SDPA Transformers, and stopped-gradient EMA JEPA."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .config import ModelConfig


def position_embedding(grid,width):
    if width%6:raise ValueError('3D sine/cosine width must be divisible by six')
    ijk=torch.stack(torch.meshgrid(*([torch.arange(grid.size,dtype=torch.float32)+.5]*3),indexing='ij'),dim=-1).reshape(-1,3)
    half=width//6;frequency=10000**(-torch.arange(half,dtype=torch.float32)/half)
    return torch.cat([torch.cat([torch.sin(ijk[:,axis:axis+1]*frequency),torch.cos(ijk[:,axis:axis+1]*frequency)],dim=1) for axis in range(3)],dim=1)


def point_ids(points,grid):
    if not torch.isfinite(points).all() or torch.any(points<grid.lower-1e-7) or torch.any(points>grid.upper+1e-7):
        raise ValueError('Observed points must be finite and inside the fixed workspace')
    ijk=((points-grid.lower)/grid.width).floor().long().clamp(0,grid.size-1)
    return (ijk[:,0]*grid.size+ijk[:,1])*grid.size+ijk[:,2]


class PointTokenizer(nn.Module):
    def __init__(self,config):
        super().__init__();self.grid=config.grid;self.width=config.width
        self.mlp=nn.Sequential(nn.Linear(3,32),nn.GELU(),nn.Linear(32,config.width))

    def forward(self,points,valid=None):
        if valid is not None:points=points[valid]
        ids=point_ids(points,self.grid)
        ijk=torch.stack([ids//self.grid.size**2,(ids//self.grid.size)%self.grid.size,ids%self.grid.size],dim=1)
        centers=self.grid.lower+(ijk.to(points.dtype)+.5)*self.grid.width
        features=self.mlp((points-centers)/self.grid.width)
        pooled=features.new_full((self.grid.cells,self.width),-float('inf'))
        pooled=pooled.scatter_reduce(0,ids[:,None].expand(-1,self.width),features,reduce='amax',include_self=True)
        present=torch.zeros(self.grid.cells,dtype=torch.bool,device=points.device);present[ids]=True
        return torch.where(present[:,None],pooled,torch.zeros_like(pooled)),present


class Block(nn.Module):
    def __init__(self,width,heads):
        super().__init__();self.heads=heads
        self.n1=nn.LayerNorm(width);self.qkv=nn.Linear(width,3*width);self.proj=nn.Linear(width,width)
        self.n2=nn.LayerNorm(width);self.mlp=nn.Sequential(nn.Linear(width,4*width),nn.GELU(),nn.Linear(4*width,width))

    def forward(self,x,padding):
        batch,length,width=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(batch,length,3,self.heads,width//self.heads).permute(2,0,3,1,4).unbind(0)
        allowed=(~padding)[:,None,None,:]
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=allowed,dropout_p=0.)
        x=x+self.proj(y.transpose(1,2).reshape(batch,length,width))
        return x+self.mlp(self.n2(x))


def pack(sequences):
    if any(len(x)==0 for x in sequences):raise ValueError('Need at least one observed context cell')
    x=pad_sequence(sequences,batch_first=True)
    lengths=torch.tensor([len(v) for v in sequences],device=x.device)
    padding=torch.arange(x.shape[1],device=x.device)[None,:]>=lengths[:,None]
    return x,padding,lengths


class Encoder(nn.Module):
    def __init__(self,config):
        super().__init__();self.config=config;self.tokenizer=PointTokenizer(config)
        self.register_buffer('position',position_embedding(config.grid,config.width))
        self.blocks=nn.ModuleList([Block(config.width,config.heads) for _ in range(config.depth)])
        self.norm=nn.LayerNorm(config.width)

    def forward(self,clouds,keep=None):
        sequences=[];indices=[]
        for i,cloud in enumerate(clouds):
            content,present=self.tokenizer(cloud)
            selected=torch.ones_like(present) if keep is None else keep[i]
            if selected is None:selected=present
            index=torch.nonzero(selected,as_tuple=True)[0];indices.append(index)
            sequences.append((content+self.position)[index])
        x,padding,lengths=pack(sequences)
        for block in self.blocks:x=block(x,padding)
        x=self.norm(x)
        return [x[i,:n] for i,n in enumerate(lengths.tolist())],indices


class GridJEPA(nn.Module):
    def __init__(self,config=ModelConfig()):
        super().__init__();self.config=config;self.student=Encoder(config)
        self.teacher=copy.deepcopy(self.student).requires_grad_(False).eval()
        self.context_projection=nn.Linear(config.width,config.predictor_width)
        self.mask_token=nn.Parameter(torch.zeros(1,config.predictor_width));nn.init.trunc_normal_(self.mask_token,std=.02)
        self.register_buffer('query_position',position_embedding(config.grid,config.predictor_width))
        self.predictor=nn.ModuleList([Block(config.predictor_width,config.heads) for _ in range(config.predictor_depth)])
        self.predictor_norm=nn.LayerNorm(config.predictor_width)
        self.output=nn.Linear(config.predictor_width,config.width)

    def train(self,mode=True):
        super().train(mode);self.teacher.eval();return self

    @torch.no_grad()
    def update_teacher(self,momentum):
        for target,online in zip(self.teacher.parameters(),self.student.parameters()):
            target.mul_(momentum).add_(online,alpha=1-momentum)

    def context(self,examples):
        clouds=[];keep=[]
        for example in examples:
            if example['mode']=='block':
                mask=example['mask'].bool();ids=point_ids(example['full'],self.config.grid)
                # Filter raw points BEFORE any MLP/pooling, not after encoding.
                clouds.append(example['full'][~mask[ids]]);keep.append(~mask)
            elif example['mode']=='camera':
                clouds.append(example['partial']);keep.append(None)
            else:raise ValueError('Mode must be block or camera')
        return self.student(clouds,keep)

    def predict_context(self,context,indices):
        sequences=[];starts=[]
        query=self.mask_token+self.query_position
        for state,index in zip(context,indices):
            x=self.context_projection(state)+self.query_position[index]
            starts.append(len(x));sequences.append(torch.cat([x,query],dim=0))
        x,padding,_=pack(sequences)
        for block in self.predictor:x=block(x,padding)
        x=self.output(self.predictor_norm(x))
        return torch.stack([x[i,start:start+self.config.grid.cells] for i,start in enumerate(starts)])

    def infer(self,partial_clouds):
        """Prediction needs only observed XYZ. No teacher/full cloud/labels argument."""
        examples=[dict(mode='camera',partial=p) for p in partial_clouds]
        context,indices=self.context(examples)
        return self.predict_context(context,indices)

    def forward(self,examples):
        context,indices=self.context(examples);pred=self.predict_context(context,indices)
        with torch.no_grad():
            targets=torch.stack(self.teacher([e['full'] for e in examples])[0])
            targets=F.layer_norm(targets.float(),(self.config.width,))
            surface=[];selected=[]
            for e in examples:
                occupied=torch.zeros(self.config.grid.cells,dtype=torch.bool,device=pred.device)
                occupied[point_ids(e['full'],self.config.grid)]=True;surface.append(occupied)
                selected.append(e['mask'].bool() if e['mode']=='block' else torch.ones_like(occupied))
        return pred,targets,torch.stack(selected),torch.stack(surface)


def balanced_loss(pred,target,targets,surface,reduction='mean'):
    target=F.layer_norm(target.float(),(target.shape[-1],))
    error=F.smooth_l1_loss(pred.float(),target,reduction='none',beta=1.).mean(-1)
    values=[]
    for i in range(len(pred)):
        groups=[targets[i]&surface[i],targets[i]&~surface[i]]
        means=[error[i][group].mean() for group in groups if group.any()]
        if not means:raise ValueError('Example has no target cells')
        values.append(torch.stack(means).mean())
    result=torch.stack(values)
    return result.mean() if reduction=='mean' else result
