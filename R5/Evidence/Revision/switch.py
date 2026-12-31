"""Image substitution at full integrator boundaries, fixed time grid and frozen weights."""
from common import *
import math,torch
from torch.nn import functional as F
from ctmcot.solver import Field,advance
from ctmcot.dynamics import grid_edges,diffuse
class Segment:
    def __init__(self,model,row):
        self.m=model; self.row=safe_stimulus(row)
        self.d=d=model.dynamics; self.c=c=model.cfg
        check(c.method in ARMS and c.steps==(12 if c.method=='rk4' else 48) and c.score_init=='zero' and c.slots_for(row['dataset'])==len(d.slots),'switch config')
        mem,self.blocks,self.tokens=model.memory(self.row)
        self.edges=grid_edges(self.blocks,mem.device)
        self.pool=mem.mean(0)
        self.key=self.heads(d.k(mem));self.value=self.heads(d.v(mem))
        h=d.slots+d.init(self.pool)
        self.initial=(h,h.new_zeros((c.heads,len(h),len(mem))))
        self.calls=0
    def heads(self,x):return x.view(len(x),self.c.heads,-1).transpose(0,1)
    def drive(self,h,t):
        phase=self.d.time(h.new_tensor([math.sin(t),math.cos(t)]))
        return self.heads(self.d.q(h)+phase)@self.key.transpose(-1,-2)/math.sqrt(self.c.width//self.c.heads)
    def read(self,s):
        a=s.softmax(-1)
        return a,(a@self.value).transpose(0,1).reshape(len(self.d.slots),self.c.width)
    def field(self,t,y,instant):
        self.calls+=1;h,s=y;d=self.d;c=self.c
        raw=self.drive(h,t)
        _,u=self.read(raw if instant else s)
        x=torch.cat((h,u,self.pool.expand_as(h)),-1)
        th=h+torch.sigmoid(d.gate(x))*(d.proposal(x)-h)
        ah=(c.tau_floor+F.softplus(d.thought_tau(x))).reciprocal()
        if instant:ts=s;rate=h.new_zeros(())
        else:
            rate=(c.tau_floor+F.softplus(d.score_tau(h))).reciprocal().T.unsqueeze(-1)
            ts=raw+c.diffusion*diffuse(s,self.edges) if c.diffusion else raw
        return Field((th,ts),(ah,rate))
    def step4(self,y,start,instant=False):
        # All four RK stages see one image, even the right endpoint of the last old step.
        before=self.calls;h=1/self.c.steps
        if self.c.method=='discrete':
            for i in range(start,start+4):
                u,a=self.field(i*h,y,instant)
                y=tuple(x+(-torch.expm1(-r*h))*(v-x) for x,v,r in zip(y,u,a,strict=True))
        else:
            def rhs(t,x):return self.field(t,x,instant).derivative(x)
            t=(start//4)*h
            k1=rhs(t,y)
            k2=rhs(t+h/2,advance(y,[k1],[.5],h))
            k3=rhs(t+h/2,advance(y,[k2],[.5],h))
            k4=rhs(t+h,advance(y,[k3],[1],h))
            y=advance(y,[k1,k2,k3,k4],[1/6,1/3,1/3,1/6],h)
        check(self.calls-before==4,'field count');return y
    def decode(self,y,nfe,instant=False):
        h,s=y
        a,u=self.read(self.drive(h,nfe/48) if instant else s)
        states=torch.cat([h,h.mean(0,keepdim=True),u.mean(0,keepdim=True)])
        prefix=torch.cat([self.tokens.float(),self.m.readout(states)])
        logits=self.m.choices(self.row,prefix)
        check(bool(torch.isfinite(logits).all()),'nonfinite response')
        return dict(nfe=nfe,prediction=int(logits.argmax()),choice_log_likelihoods=logits.tolist(),
          visual_mass=float(sum(a[...,i:i+w*z].sum(-1).mean() for i,w,z in self.blocks)),
          extra_score_calls=int(instant))
def parity(model,row):
    # Independently compare all 12 common boundaries with the unchanged native solver.
    q=safe_stimulus(row);guess,scores,z=model.answer(q,trace=True)
    engine=Segment(model,q);y=engine.initial;err=0.
    for i in range(0,48,4):
        y=engine.step4(y,i)
        expected=z.trajectory[(i+4)*model.cfg.steps//48][1]
        for a,b in zip(y,expected):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-5)
            err=max(err,float((a-b).abs().max()))
    out=engine.decode(y,48)
    check(out['prediction']==guess and engine.calls==z.work.nfe==48,'solver discrepancy')
    torch.testing.assert_close(torch.tensor(out['choice_log_likelihoods']),torch.tensor(scores),rtol=1e-4,atol=2e-5)
    return dict(id=q['id'],nfe=engine.calls,max_state_error=err,max_score_error=max(abs(a-b) for a,b in zip(scores,out['choice_log_likelihoods'])))
def intervention(model,first,last,pair,guard):
    a,b=Segment(model,first),Segment(model,last)
    check(a.row['group']!=b.row['group'] and a.blocks==b.blocks and a.blocks and torch.equal(a.tokens,b.tokens) and a.row['choices']==b.row['choices'],'non-comparable switch')
    cache={};y=a.initial;traces=[]
    for i in range(0,36,4):
        y=a.step4(y,i)
        if i+4 in (12,24,36):cache[i+4]=(y,a.decode(y,i+4))
    for cut,mode in SWITCH:
        y,early=cache[cut];out=[];count=b.calls
        if mode=='reset':y=(y[0],torch.zeros_like(y[1]))
        for i in range(cut,48,4):
            guard()
            y=b.step4(y,i,mode=='instant')
            out.append(b.decode(y,i+4,mode=='instant'))
        check(b.calls-count+cut==48,'cut NFE')
        traces.append(dict(cut=cut,mode=mode,initial=early,after=out,nfe=48))
    check(a.calls==36 and b.calls==sum(48-t for t,_ in SWITCH),'cache accounting')
    return dict(id=first['id'],to=last['id'],answer_A=first['answer'],answer_B=last['answer'],
                pair=pair['pair'],template=pair['template'],traces=traces,
                actual_shared_nfe=a.calls+b.calls,actual_readouts=len(cache)+sum(len(r['after']) for r in traces))

