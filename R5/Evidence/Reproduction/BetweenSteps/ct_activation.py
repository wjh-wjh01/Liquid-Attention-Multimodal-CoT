"""Keep solver intermediates and a bounded number of input tokens' Qwen activations.
No changes to the data path, logits, loss, optimizer, dropout, or solver calls.
"""
import dataclasses
import torch

MAX_TOKENS=480

class Retention:
    def __init__(self,net,cap=MAX_TOKENS):
        self.net=net
        self.cap=cap
        self.original=net.dynamics.cfg
        self.layers=list(net.backbone.lm.get_base_model().model.layers)
        if len(self.layers)!=28 or not all(layer.gradient_checkpointing for layer in self.layers):
            raise RuntimeError('Expected checkpointed Qwen2.5-7B layers')
        self.handles=[net.register_forward_pre_hook(self.begin),
            net.backbone.lm.register_forward_pre_hook(self.choose,with_kwargs=True)]
        self.reset()
    def reset(self):
        self.micro=0
        self.used=0
        self.kept=0
        self.replayed=0
        self.tokens=0
        self.max_tokens=0
    def begin(self,net,args):
        if net.training and torch.is_grad_enabled():
            self.used=0
            self.micro+=1
    def choose(self,net,args,kwargs):
        if not net.training or not torch.is_grad_enabled():return
        x=kwargs['inputs_embeds']
        n=x.shape[0]*x.shape[1]
        retain=self.used+n<=self.cap
        if retain:
            self.used+=n
            self.tokens+=n
            self.kept+=1
            self.max_tokens=max(self.max_tokens,self.used)
        else:self.replayed+=1
        for layer in self.layers:layer.gradient_checkpointing=not retain
    def stats(self):
        return dict(examples=self.micro,kept_lm_calls=self.kept,recomputed_lm_calls=self.replayed,
                    kept_lm_tokens=self.tokens,max_retained_tokens=self.max_tokens,cap=self.cap)
    def remove(self):
        for h in self.handles:h.remove()
        self.handles.clear()
        for layer in self.layers:layer.gradient_checkpointing=True
        self.net.dynamics.cfg=self.original

def attach(net,cap=MAX_TOKENS):
    obj=Retention(net,cap)
    net.dynamics.cfg=dataclasses.replace(net.cfg,recompute=False)
    return obj
