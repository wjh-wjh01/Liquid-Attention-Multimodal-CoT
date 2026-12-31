"""No Hub requests, no publication metrics. Exercise both transformer families."""
import json
import tempfile
import unittest
from pathlib import Path
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (PreTrainedTokenizerFast, CLIPVisionConfig, CLIPVisionModel,
                          CLIPImageProcessor, Qwen2Config, Qwen2ForCausalLM,
                          LlamaConfig, LlamaForCausalLM)
from multi import Multi, KEYS
from ctdata import load

torch.set_num_threads(1)


def fixture(p, llama=False):
    torch.manual_seed(20)
    lm, vision = p/'lm', p/'vi'
    tok = Tokenizer(models.WordLevel({'[UNK]':0,'[EOS]':1,'red':2,'blue':3,
                'one':4,'two':5,'?':6,'color':7}, unk_token='[UNK]'))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token='[UNK]',
                            eos_token='[EOS]').save_pretrained(lm)
    config_cls, net = (LlamaConfig,LlamaForCausalLM) if llama else (Qwen2Config,Qwen2ForCausalLM)
    net(config_cls(vocab_size=8, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=1024, bos_token_id=0, eos_token_id=1)).save_pretrained(lm)
    CLIPVisionModel(CLIPVisionConfig(hidden_size=24, intermediate_size=48,
        num_hidden_layers=1, num_attention_heads=4, image_size=16,
        patch_size=8)).save_pretrained(vision)
    CLIPImageProcessor(size={'shortest_edge':16},crop_size={'height':16,'width':16}).save_pretrained(vision)
    for k,split in enumerate(['train','dev','test']):
        lines = []
        for j in range(4):
            item = str(k*10+j)
            img = item+'.png'
            Image.new('RGB',(18,18),(40*k,10,20+j*45)).save(p/img)
            lines.append(json.dumps(dict(dataset='ScienceQA',id=item,group='g'+item,
                question='color?',images=[img],choices=['red one','blue','one two'],
                answer=j%3,rationale='one. two.')))
        (p/(split+'.jsonl')).write_text('\n'.join(lines)+'\n',encoding='utf8')
    return lm,vision


def small(llama=False):
    return dict(profile='llama1b' if llama else 'qwen7b', attention='paper',
                thoughts=5, rank=2, alpha=4, dropout=0.0, rationale_weight=0.1)


class BranchTests(unittest.TestCase):
    def test_qwen(self):
        self.exercise(False)

    def test_llama(self):
        self.exercise(True)

    def exercise(self, llama):
        with tempfile.TemporaryDirectory() as name:
            self.check_model(Path(name), llama)
            import gc
            gc.collect()

    def check_model(self, p, llama):
        lm, vi = fixture(p,llama)
        row = load(p/'train.jsonl')[0]
        m = Multi(small(llama),lm,vi,device='cpu',tiny=True)
        self.assertEqual(set(m.multimodal_latent_attn.state_dict()), KEYS)
        m.check(row)
        m.train()
        m.stage(2)
        expected_vision = not llama
        self.assertEqual(any(x.requires_grad for x in m.vision.parameters()),expected_vision)
        before = m.count
        loss = m(row,0)
        loss.backward()
        self.assertEqual(m.count - before,5)
        ad = dict(m.multimodal_latent_attn.named_parameters())
        for key, param in ad.items():
            self.assertIsNotNone(param.grad,key)
            self.assertTrue(torch.isfinite(param.grad).all(),key)
        self.assertGreater(float(ad['attn.in_proj_weight'].grad.norm()),0)
        grads = {k:v.grad.clone() for k,v in m.named_parameters() if v.requires_grad}
        m.zero_grad(set_to_none=True)
        _,full,_ = m.compute(row,0,reference=True)
        full.backward()
        torch.testing.assert_close(loss,full,rtol=2e-4,atol=1e-5)
        for k, v in m.named_parameters():
            if k in grads:
                torch.testing.assert_close(v.grad,grads[k],rtol=2e-3,atol=2e-5)
        m.eval()
        with torch.no_grad():
            v = m.compute(row)[0]
            hidden = dict(row,answer=2,rationale='blue red one')
            self.assertTrue(torch.equal(v,m.compute(hidden)[0]))
            alt = dict(row, _paths=load(p/'train.jsonl')[3]['_paths'])
            self.assertGreater(float((v-m.compute(alt)[0]).abs().max()),1e-8)
        m.use_multimodal_coconut=False
        with self.assertRaises(RuntimeError):
            m.compute(row)

class Lifecycle(unittest.TestCase):
    def test_resume(self):
        import gc
        with tempfile.TemporaryDirectory() as name:
            self.run_case(Path(name))
            gc.collect()

    def run_case(self,p):
        import engine
        from protocol import dataset, schedule
        from ctdata import draw
        lm, vi = fixture(p)
        paths = {n:p/(n+'.jsonl') for n in ('train','dev','test')}
        rows, info = dataset(paths, strict=False)
        c = dict(small(), batch=2, stages=[1,1,1], selection=[2,3],
                 rates={'new':1e-4,'language':2e-5,'vision':1e-5}, warmup=1)
        self.assertEqual(draw(rows['train'],13,1,64),schedule(rows['train'],13,1,64))
        with self.assertRaises(ValueError):
            dataset(dict(paths, dev=paths['train']),strict=False)
        with self.assertRaises(ValueError):
            dataset(paths)
        def run(where,task,**kw):
            return engine.experiment(c,(lm,vi,None),rows,info,13,p/where,task,
                                     device='cpu',tiny=True,**kw)
        run('check','smoke')
        run('split','train',until=1)
        with self.assertRaises(FileNotFoundError):
            run('split','test')
        b=run('split','train',resume=True)
        a=run('whole','train')
        self.assertEqual(a['selected'],b['selected'])
        for name in ('split','whole'):
            stats=run(name,'test',states=2)
            self.assertEqual(stats['attention_calls'],20)
            self.assertTrue((p/name/'test/thoughts.npz').is_file())
        x,y=[torch.load(p/n/'last.pt',weights_only=True)['state'] for n in ('split','whole')]
        for k in x:
            torch.testing.assert_close(x[k],y[k],atol=0,rtol=0)
        c['thoughts']=10
        with self.assertRaises(ValueError):
            run('split','train',resume=True)


class Evidence(unittest.TestCase):
    def test_pairing(self):
        import numpy as np
        from compare import paired, vector
        delta=np.array([[1.,1.,0.],[0.,1.,1.],[-1.,0.,0.]])
        a=paired(delta,['a','a','b'],500)
        self.assertAlmostEqual(a['difference_pp'],100/3)
        self.assertEqual(a,paired(delta,['a','a','b'],500))
        self.assertEqual(paired(np.zeros((3,3)),list('abc'),300)['conditional_ci95_pp'],[0.,0.])
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'predictions.jsonl'
            row=dict(id='a',group='g',dataset='ScienceQA',answer=0,prediction=0,correct=True,
                     seed=13,method='rk4',steps=12,nfe=48,checkpoint='selected')
            gold={'a':dict(group='g',answer=0,choices=['A','B'])}
            p.write_text(json.dumps(row))
            self.assertEqual(vector(p,gold,13,'rk4').tolist(),[1.])
            for key,bad in [('seed',42),('answer',1),('steps',48),('correct',False),('nfe',4)]:
                p.write_text(json.dumps(dict(row,**{key:bad})))
                with self.assertRaises(ValueError):
                    vector(p,gold,13,'rk4')
            p.write_text((json.dumps(row)+'\n')*2)
            with self.assertRaises(ValueError):
                vector(p,gold,13,'rk4')

    def test_digest(self):
        from multi import official_class
        with tempfile.TemporaryDirectory() as td:
            q=Path(td)/'OmniMod_base.py'
            q.write_text('raise RuntimeError("unverified module executed")')
            with self.assertRaises(ValueError):
                official_class(q)

    def test_upstream_if_supplied(self):
        import os
        from multi import official_class, EquationAttention
        if not os.environ.get('MCOUT_SOURCE'):
            self.skipTest('Set MCOUT_SOURCE to the verified upstream file for this test')
        impl=official_class(os.environ['MCOUT_SOURCE'])
        a=impl(llm_hidden_dim=32,mixed_dim=32,num_heads=8)
        b=EquationAttention(32,32)
        b.load_state_dict(a.state_dict(),strict=True)
        pairs=[torch.randn(2,32,requires_grad=True),torch.randn(2,7,32,requires_grad=True)]
        x,y=a(*pairs),b(*pairs)
        torch.testing.assert_close(x,y,atol=2e-5,rtol=2e-4)
        for v,u in zip(torch.autograd.grad(x[:,:,0].sum(),pairs),torch.autograd.grad(y[:,:,0].sum(),pairs)):
            torch.testing.assert_close(v,u,atol=2e-5,rtol=2e-4)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            lm,vi=fixture(p)
            m=Multi(dict(small(),thoughts=10,attention='upstream'),lm,vi,
                    os.environ['MCOUT_SOURCE'],device='cpu',tiny=True)
            row=load(p/'train.jsonl')[0]
            loss=m(row,0)
            loss.backward()
            self.assertEqual(m.count,10)
            self.assertGreater(float(m.multimodal_latent_attn.attn.in_proj_weight.grad.norm()),0)
            m.check(row)
            del loss,m
            import gc
            gc.collect()

if __name__ == '__main__':
    unittest.main(verbosity=2)
