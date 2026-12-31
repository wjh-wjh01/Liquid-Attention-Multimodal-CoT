"""In-process memoization for immutable train inputs. Never serialize features."""
import os, functools
from collections import Counter
import torch
from ctmcot import dynamics

class Frozen:
 def __init__(self,net):
  self.net=net
  b=net.backbone
  self.b=b
  self.raw=(b.encode,b.patches,dynamics.grid_edges,net.stage)
  encode,patches,edges,stage=self.raw
  self.stats=Counter()
  self.images={}
  self.allowed=False
  self.size=0
  self.vision_params=tuple(b.vision.parameters())
  def set_stage(s):
   stage(s)
   self.allowed=(s in (0,1) and not b.vision_active and not b.vision.training and
                 not any(p.requires_grad for p in self.vision_params))
   if not self.allowed:
    self.images.clear()
    self.size=0
  @functools.lru_cache(maxsize=65536)
  def tokens(text):
   self.stats['text_miss']+=1
   return tuple(encode(text))
  def ids(s):
   if not net.training:return encode(s)
   self.stats['text']+=1
   return list(tokens(s))
  @functools.lru_cache(maxsize=512)
  def graph(blocks,device,default):
   self.stats['edge_miss']+=1
   return edges(blocks,device)
  def grid(blocks,device):
   if not net.training:return edges(blocks,device)
   self.stats['edge']+=1
   return graph(tuple(map(tuple,blocks)),device,torch.get_default_dtype())
  def visual(paths):
   if not (self.allowed and net.training and not b.vision.training and not b.vision_active and
           len(paths)==1 and not torch.is_autocast_enabled()):
    self.stats['bypass']+=1
    yield from patches(paths)
    return
   p=paths[0]
   st=os.stat(p)
   k=(os.fspath(p),st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
   self.stats['clip']+=1
   z=self.images.get(k)
   if z is not None:
    self.stats['hit']+=1
    yield z.to(device=self.vision_params[0].device,dtype=torch.float32)
    return
   x,=patches(paths)
   # CLIP runs in BF16. Store only when the round-trip exactly reproduces
   # every FP32 output bit, with a fixed host memory budget and no GPU pool.
   if not x.requires_grad and x.is_contiguous() and x.dtype==torch.float32:
    y=x.detach().to(torch.bfloat16)
    n=y.numel()*y.element_size()
    if self.size+n<=2560*1024**2 and torch.equal(y.float().view(torch.int32),x.view(torch.int32)):
     self.images[k]=y.cpu()
     self.size+=n
   yield x
  b.encode=ids
  b.patches=visual
  dynamics.grid_edges=grid
  net.stage=set_stage
  self.caches=(tokens,graph)
 def snapshot(self):
  return dict(self.stats,entries=len(self.images),bytes=self.size,clip_allowed=self.allowed)
 def remove(self):
  self.b.encode,self.b.patches,dynamics.grid_edges,self.net.stage=self.raw
  for f in self.caches:f.cache_clear()
  self.images.clear()
  self.size=0
