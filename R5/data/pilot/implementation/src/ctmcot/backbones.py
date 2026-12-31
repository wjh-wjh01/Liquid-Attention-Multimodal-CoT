"""Tiny offline components and optional pinned Qwen2/CLIP adapters."""

import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn


class Tiny(nn.Module):
    stop = 256

    def __init__(self, width):
        super().__init__()
        self.width = self.visual_width = width
        self.words = nn.Embedding(257, width)
        self.image = nn.Conv2d(3, width, kernel_size=8, stride=8)
        self.rnn = nn.GRU(width, width, batch_first=True)
        self.out = nn.Linear(width, 257)

    def encode(self, s):
        return list(s.encode("utf8"))

    def decode(self, ids):
        return bytes(ids).decode("utf8", "replace")

    def tokens(self, ids):
        return self.words(torch.tensor(ids, device=self.words.weight.device, dtype=torch.long))

    def patches(self, paths):
        for path in paths:
            with Image.open(path) as im:
                a = np.asarray(im.convert("RGB").resize((32, 32)), dtype=np.float32) / 127.5 - 1
            v = torch.from_numpy(a).permute(2, 0, 1).to(self.words.weight.device)
            yield self.image(v.unsqueeze(0))[0].flatten(1).T

    def logits(self, prefix, target_ids, n):
        x = torch.cat([prefix, self.tokens(target_ids)], 0)
        y, _ = self.rnn(x.unsqueeze(0))
        return self.out(y[0, -n:])


def location(name, revision, allow):
    if Path(name).is_dir():
        return {"local_files_only": True}
    if not re.fullmatch("[a-fA-F0-9]{40}", revision):
        raise ValueError(f"Pin {name} to a full Hub commit or provide an immutable local directory")
    return {"revision": revision, "local_files_only": not allow}


class Transformers(nn.Module):
    def __init__(self, c, device, allow=False):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            CLIPImageProcessor,
            CLIPVisionModel,
        )

        lang = location(c.language, c.language_revision, allow)
        vision = location(c.vision, c.vision_revision, allow)
        types = {
            "torch_dtype": torch.bfloat16
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float32,
            "use_safetensors": True,
            "trust_remote_code": False,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(c.language, **lang, trust_remote_code=False)
        self.processor = CLIPImageProcessor.from_pretrained(c.vision, **vision)
        self.stop = self.tokenizer.eos_token_id
        if self.stop is None:
            raise ValueError("tokenizer must define EOS")
        from . import measure
        model, details = AutoModelForCausalLM.from_pretrained(c.language, **lang, **types, output_loading_info=True)
        measure.check_load("qwen",model,details)
        if model.config.model_type != "qwen2":
            raise ValueError("hf backend expects Qwen2 or Qwen2.5")
        encoder, details = CLIPVisionModel.from_pretrained(c.vision, **vision, **types, output_loading_info=True)
        measure.check_load("clip",encoder,details)
        self.width = model.config.hidden_size
        self.visual_width = encoder.config.hidden_size
        self.limit = model.config.max_position_embeddings

        def adapt(m):
            spec = LoraConfig(
                r=c.rank,
                lora_alpha=c.alpha,
                lora_dropout=c.dropout,
                target_modules=["q_proj", "v_proj"],
                bias="none",
            )
            return get_peft_model(m, spec)

        if c.recompute:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.lm = adapt(model)
        self.vision = adapt(encoder)
        self.vision_active = False
        self.vision.eval()

    def train(self, mode=True):
        super().train(mode)
        if not self.vision_active:
            self.vision.eval()
        return self

    def activate(self, active):
        self.vision_active = active
        self.vision.train(self.training and active)
        for k, p in self.vision.named_parameters():
            if "lora_" in k:
                p.requires_grad_(active)

    def encode(self, s):
        return self.tokenizer.encode(s, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def tokens(self, ids):
        w = self.lm.get_input_embeddings()
        return w(torch.tensor(ids, device=w.weight.device, dtype=torch.long))

    def patches(self, paths):
        if not paths:
            return
        images = []
        for p in paths:
            with Image.open(p) as im:
                images.append(im.convert("RGB"))
        param = next(self.vision.parameters())
        x = self.processor(images=images, return_tensors="pt").pixel_values.to(param)
        yield from self.vision(pixel_values=x).last_hidden_state[:, 1:].float()

    def logits(self, prefix, target_ids, n):
        inp = self.tokens(target_ids)
        x = torch.cat([prefix.to(inp), inp], 0)
        if len(x) > self.limit:
            raise ValueError("context too long for decoder")
        return self.lm(inputs_embeds=x[None], use_cache=False, logits_to_keep=n).logits[0].float()
