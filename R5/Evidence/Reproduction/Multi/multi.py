"""ScienceQA MCOUT-Multi adaptation. Training and evaluation share the same recurrence."""
import ast
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import (AutoModelForCausalLM, AutoTokenizer, CLIPImageProcessor,
                          CLIPVisionModel, DynamicCache)
from peft import LoraConfig, get_peft_model
from PIL import Image

from ctdata import prompt, suffix

COMMIT = '516b860108d80c27f56c642700f518d62943a046'
SOURCE = 'OmniMod/models/OmniMod_base.py'
SHA = '3422ed8b71910751eaaa64b9d79230041ca65af8f0e325a345b5f18bb8491273'
URL = f'https://raw.githubusercontent.com/Hanhpt23/OmniMod/{COMMIT}/{SOURCE}'
KEYS = {'proj.weight', 'proj.bias', 'proj_back.weight', 'proj_back.bias',
        'attn.in_proj_weight', 'attn.in_proj_bias', 'attn.out_proj.weight',
        'attn.out_proj.bias', 'norm.weight', 'norm.bias', 'final_norm.weight',
        'final_norm.bias'}


def official_class(source):
    """Import only the verified class. Never import a checkout or its dependencies."""
    raw = Path(source).read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError(f'Wrong OmniMod_base.py. Expected commit {COMMIT}.')
    tree = ast.parse(raw.decode('utf8'))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)
             and n.name == 'MultimodalLatentAttention']
    if len(nodes) != 1:
        raise ValueError('Expected exactly one upstream attention class.')
    env = dict(nn=nn, torch=torch, F=F, __name__='pinned_mcout')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), SOURCE, 'exec'), env)
    return env['MultimodalLatentAttention']


class EquationAttention(nn.Module):
    """Independent two-normalization implementation. No claim of code equivalence."""
    def __init__(self, llm_hidden_dim, mixed_dim, num_heads=8):
        super().__init__()
        self.proj = nn.Linear(llm_hidden_dim, mixed_dim)
        self.attn = nn.MultiheadAttention(mixed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(mixed_dim)
        self.proj_back = nn.Linear(mixed_dim, llm_hidden_dim)
        self.final_norm = nn.LayerNorm(llm_hidden_dim)

    def forward(self, hidden, visual):
        q = self.proj(hidden[:, None])
        z = self.attn(q, visual, visual, need_weights=False)[0]
        return self.final_norm(self.proj_back(self.norm(z + q)))


def load_backbone(cls, path, dtype, vision=False):
    model, info = cls.from_pretrained(
        path, local_files_only=True, torch_dtype=dtype, use_safetensors=True,
        output_loading_info=True, attn_implementation='sdpa')
    # A combined CLIP snapshot also contains text encoders and projection heads.
    unexpected = [s for s in info.get('unexpected_keys', [])
                  if not (vision and s.startswith(('text_model.', 'text_projection.',
                          'visual_projection.', 'logit_scale', 'logit_bias')))]
    if unexpected or any(info.get(k) for k in ('missing_keys','error_msgs','mismatched_keys')):
        raise ValueError(f'Backbone loading mismatch: {str(info)[:1400]}')
    return model


class Multi(nn.Module):
    def __init__(self, cfg, lm_dir, clip_dir, upstream=None, device='cuda', tiny=False):
        super().__init__()
        self.cfg = cfg
        self.use_coconut = self.use_multimodal_coconut = True
        self.num_latent_thoughts = cfg['thoughts']
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == 'cuda' else torch.float32
        self.tok = AutoTokenizer.from_pretrained(lm_dir, local_files_only=True,
                                                  trust_remote_code=False)
        self.proc = CLIPImageProcessor.from_pretrained(clip_dir, local_files_only=True)
        if self.tok.eos_token_id is None:
            raise ValueError('No EOS token')
        lm = load_backbone(AutoModelForCausalLM, lm_dir, self.dtype)
        vi = load_backbone(CLIPVisionModel, clip_dir, self.dtype, vision=True)
        h = lm.config.hidden_size
        if not tiny:
            expected = (('qwen2',3584,1024,14) if cfg['profile']=='qwen7b'
                        else ('llama',2048,768,32))
            got = (lm.config.model_type, h, vi.config.hidden_size, vi.config.patch_size)
            if got != expected:
                raise ValueError(f'Wrong model profile {got}, expected {expected}')
        self.limit = lm.config.max_position_embeddings
        self.lm = get_peft_model(lm, LoraConfig(
            r=cfg['rank'], lora_alpha=cfg['alpha'], lora_dropout=cfg['dropout'],
            target_modules=['q_proj','v_proj'], bias='none'))
        self.vision = get_peft_model(vi, LoraConfig(
            r=cfg['rank'], lora_alpha=cfg['alpha'], lora_dropout=cfg['dropout'],
            target_modules=['q_proj','v_proj'], bias='none'))
        self.bridge = nn.Linear(vi.config.hidden_size, h)
        typ = official_class(upstream) if cfg['attention']=='upstream' else EquationAttention
        self.multimodal_latent_attn = typ(llm_hidden_dim=h, mixed_dim=h, num_heads=8)
        if set(self.multimodal_latent_attn.state_dict()) != KEYS:
            raise RuntimeError('Attention schema changed')
        self.to(self.device)
        self.count = 0
        self.multimodal_latent_attn.register_forward_hook(self._count)
        self.stage(0)

    def _count(self, module, args, output):
        self.count += 1

    def stage(self, s):
        active = s == 2 and self.cfg['profile'] == 'qwen7b'
        for name, p in self.vision.named_parameters():
            p.requires_grad_(active and 'lora_' in name)
        self.vision.train(self.training and active)

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def tokens(self, ids):
        return self.lm.get_input_embeddings()(torch.tensor([ids], device=self.device,
                                                          dtype=torch.long))

    def inputs(self, row):
        ids = self.encode(prompt(row))
        if len(ids) > 4096:
            ids = self.encode(prompt(row, False))
        if not ids or len(ids)>4096 or len(row['_paths']) != 1:
            raise ValueError('Expected one image and a valid prompt')
        with Image.open(row['_paths'][0]) as im:
            px = self.proc(images=im.convert('RGB'), return_tensors='pt').pixel_values
        patch = self.vision(pixel_values=px.to(self.device,self.dtype)).last_hidden_state[:,1:]
        visual = self.bridge(patch.float())
        x = torch.cat((visual.to(self.dtype), self.tokens(ids)), dim=1)
        if x.size(1) + self.num_latent_thoughts + 256 > self.limit:
            raise ValueError('Context window exceeded')
        return x, visual

    def body(self, x, past):
        # New cache object for each call. K/V tensors stay on the autograd graph.
        cache = DynamicCache.from_legacy_cache(past)
        result = self.lm.get_base_model().model(
            inputs_embeds=x, use_cache=True, past_key_values=cache, return_dict=True)
        return result.last_hidden_state, result.past_key_values.to_legacy_cache()

    @torch.no_grad()
    def full_prefix(self, prefix, first, tail=None):
        """Recompute every position of every layer. No cache object or past tensors.

        Preserve the BF16 matrix row groups of prefill, each recurrent token,
        and teacher forcing. A single wide GEMM/SDPA call rounds differently.
        Only an evaluation reference. Each invocation starts from raw embeddings.
        """
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        net = self.lm.get_base_model().model
        if self.training or net.has_sliding_layers or net.config.model_type != 'qwen2':
            raise ValueError('Expected eval-mode full-attention Qwen2')
        parts = [prefix[:, :first].contiguous()]
        parts.extend(prefix[:, k:k+1].contiguous() for k in range(first, prefix.shape[1]))
        if tail is not None and tail.shape[1]:
            parts.append(tail)
        starts = [0]
        for part in parts:
            starts.append(starts[-1]+part.shape[1])
        pos = [torch.arange(i,j,device=prefix.device) for i,j in zip(starts,starts[1:])]
        rotary = [net.rotary_emb(v, p[None]) for v,p in zip(parts,pos)]
        masks = [None if i==0 or j-i==1 else
                 (torch.arange(j,device=prefix.device)[None,:] <= p[:,None])[None,None]
                 for i,j,p in zip(starts,starts[1:],pos)]
        for layer in net.layers:
            att = layer.self_attn
            qs,ks,vs = [],[],[]
            # Rebuild all Q, K and V from all current hidden vectors, including
            # the vision/text prefix. Nothing is reused from a prior call.
            for part,(cos,sin) in zip(parts,rotary):
                h = layer.input_layernorm(part)
                shape = (1,h.size(1),-1,att.head_dim)
                q,k,v = (op(h).view(shape).transpose(1,2) for op in
                         (att.q_proj,att.k_proj,att.v_proj))
                q,k = apply_rotary_pos_emb(q,k,cos,sin)
                qs.append(q);ks.append(k);vs.append(v)
            key,value = torch.cat(ks,dim=2),torch.cat(vs,dim=2)
            rebuilt = []
            for part,q,end,mask in zip(parts,qs,starts[1:],masks):
                k,v = (x[:,:,:end,:].repeat_interleave(att.num_key_value_groups,dim=1).contiguous()
                       for x in (key,value))
                out = F.scaled_dot_product_attention(q.contiguous(),k,v,attn_mask=mask,
                        dropout_p=0.,is_causal=(end==first and first>1),scale=att.scaling)
                h = part + att.o_proj(out.transpose(1,2).contiguous().reshape(part.shape))
                rebuilt.append(h + layer.mlp(layer.post_attention_layernorm(h)))
            parts = rebuilt
        return torch.cat([net.norm(z) for z in parts],dim=1)

    def safe_call(self, fn, *args):
        if torch.is_grad_enabled() and self.training:
            return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=True)
        return fn(*args)

    def output_nll(self, h, labels, reduction):
        # Avoid materialising vocab logits for the entire prompt.
        target = torch.tensor(labels, device=h.device, dtype=torch.long)
        loss = h.new_zeros((), dtype=torch.float32)
        head = self.lm.get_output_embeddings()
        for start in range(0, len(labels), 32):
            logits = head(h[0,start:start+32]).float()
            loss = loss + F.cross_entropy(logits, target[start:start+32], reduction='sum')
        return loss if reduction == 'sum' else loss / len(labels)

    def compute(self, row, stage=None, *, reference=False, keep=False):
        if not self.use_coconut or not self.use_multimodal_coconut or self.num_latent_thoughts < 1:
            raise RuntimeError('Multi branch is disabled')
        before = self.count
        x, visual = self.inputs(row)
        prefix = x
        first = prefix.shape[1]
        replay = (reference and not self.training and not torch.is_grad_enabled()
                  and self.device.type == 'cuda' and self.cfg['profile']=='qwen7b')
        cache = ()
        trace = []
        for _ in range(self.num_latent_thoughts):
            if replay:
                h = self.full_prefix(prefix, first)
            elif reference:
                h = self.lm.get_base_model().model(inputs_embeds=prefix,
                         use_cache=False, return_dict=True).last_hidden_state
            else:
                h, cache = self.safe_call(self.body, x, cache)
            z = self.multimodal_latent_attn(h[:, -1, :].float(), visual)
            if z.shape != (1,1,x.size(-1)):
                raise RuntimeError(f'Unexpected thought shape {z.shape}')
            if keep:
                trace.append(z.detach().float().cpu()[0,0])
            x = z.to(self.dtype)
            if reference:
                prefix = torch.cat((prefix, x), 1)
        if self.count - before != self.num_latent_thoughts:
            raise RuntimeError('Measured Multi calls differ from Nt')
        if not reference:
            h, cache = self.safe_call(self.body, x, cache)
            last = h[:, -1:]
        else:
            last = None

        def score(tokens, rationale):
            y = self.encode(tokens)
            if rationale:
                y = y[:255]
            elif len(y) + 1 > 96:
                raise ValueError('Answer exceeds 96 tokens')
            labels = y + [self.tok.eos_token_id]
            tail = self.tokens(y)
            reduction = 'sum' if rationale else 'mean'
            if replay:
                h = self.full_prefix(prefix, first, tail)
                return self.output_nll(h[:, -len(labels):], labels, reduction)
            if reference:
                h = self.lm.get_base_model().model(inputs_embeds=torch.cat(
                    (prefix, tail), 1), use_cache=False, return_dict=True).last_hidden_state
                return self.output_nll(h[:, -len(labels):], labels, reduction)
            def run_tail(h0, kv, emb):
                hs = torch.cat((h0, self.body(emb, kv)[0]), 1) if y else h0
                return self.output_nll(hs, labels, reduction)
            return self.safe_call(run_tail, last, cache, tail)

        scores = torch.stack([-score(s, False) for s in row['choices']])
        loss = None
        if stage is not None:
            loss = -F.log_softmax(scores, 0)[row['answer']]
            explanation = suffix(row, stage)
            if explanation and self.cfg['rationale_weight']:
                loss = loss + self.cfg['rationale_weight'] * score(explanation, True)
        return scores, loss, trace

    def forward(self, row, stage):
        return self.compute(row, stage)[1]

    @torch.no_grad()
    def check(self, row):
        self.eval()
        a, _, cached_trace = self.compute(row, keep=True)
        b, _, full_trace = self.compute(row, reference=True, keep=True)
        latent_diff = max(float((u-v).abs().max()) for u,v in zip(cached_trace,full_trace,strict=True))
        if len(full_trace)!=self.num_latent_thoughts or not torch.isfinite(torch.tensor(latent_diff)):
            raise FloatingPointError('Full-prefix trace incomplete or nonfinite')
        diff = float((a-b).abs().max())
        tol = 0.08 if self.dtype == torch.bfloat16 else 0.0001
        if not torch.isfinite(a).all() or not torch.isfinite(b).all() or diff>tol:
            raise FloatingPointError(f'Cache vs full-prefix discrepancy {diff} > {tol}')
        return dict(max_abs_log_score_diff=diff, tolerance=tol,
                    full_recompute='layerwise_no_kv_reuse' if self.device.type=='cuda' and self.cfg['profile']=='qwen7b' else 'monolithic',
                    max_latent_diff=latent_diff, compared_latents=len(full_trace),
                    cached_scores=a.tolist(), full_prefix_scores=b.tolist(),
                    top_choice_agrees=bool(a.argmax()==b.argmax()))
