import torch,dataclasses,copy
from ctmcot.config import Config
from ctmcot.solver import solve,Field
from ctmcot.dynamics import Dynamics
def test():
 assert not torch.cuda.is_initialized()
 torch.manual_seed(13)
 c=Config(method='rk4',steps=12,score_init='zero',diffusion=.1)
 m=Dynamics(c);x=torch.randn(12,32)
 q=copy.deepcopy(m);q.cfg.carry_scores=False
 assert [k for k,v in vars(c).items()if v!=vars(q.cfg)[k]]==['carry_scores']
 y=m(x,4,[(0,3,3)],trace=True);z=q(x,4,[(0,3,3)],trace=True)
 assert y.work==z.work and y.work.nfe==48 and y.work.accepted==12
 for i in [0,1]:
  assert all(torch.equal(v,w)for v,w in zip(y.trajectory[i][1],z.trajectory[i][1]))
 assert not torch.equal(y.scores,z.scores)
 for mod,b in [(m,y),(q,z)]:
  assert mod.last_scores==mod.last_nfe==mod.last_temperatures==48
  assert torch.equal(b.trajectory[-1][1][1],b.scores) and torch.count_nonzero(b.scores)>0
  assert torch.allclose(b.attention,torch.softmax(b.scores,-1),atol=1e-6)
  (b.thoughts.square().mean()+b.context.square().mean()).backward()
  assert mod.score_tau.weight.grad.norm()>0
  mc=copy.deepcopy(mod);mc.zero_grad();mc.cfg.recompute=True
  u=mc(x,4,[(0,3,3)]);(u.thoughts.square().mean()+u.context.square().mean()).backward()
  assert torch.equal(u.context,b.context)
  for a,d in zip(mod.parameters(),mc.parameters()):assert torch.equal(a.grad,d.grad)
 for gate in [True,False]:
  hist=[];path=[]
  def field(t,x):
   hist.append(tuple(v.clone()for v in x))
   return Field((1+x[1],2+x[0]),(torch.tensor(.5),torch.tensor(.7)))
  (a,b),w=solve(field,(torch.tensor(0.),torch.tensor(0.)),'rk4',12,carry_scores=gate,record=path)
  assert len(hist)==48 and b>0
  for i in range(1,12):
   assert hist[4*i][0]==path[i][1][0] and hist[4*i][1]==(path[i][1][1] if gate else 0)
   assert hist[4*i+1][1]>0
 assert not torch.cuda.is_initialized()
 print('PASS: only carry_scores differs, shared first step, 11 boundaries, 48 field calls, final readout, two gradients and checkpoint recomputation matched.')
if __name__=='__main__':test()
