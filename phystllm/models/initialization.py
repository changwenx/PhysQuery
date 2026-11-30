"""Initialization used by the main random_gpt2 experiment."""
import torch
from torch import nn

def randomize_pretrained(model,seed):
    """Keep transformer architecture and trainability masks, reset its weights."""
    from transformers.pytorch_utils import Conv1D
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        def initialize(module):
            if isinstance(module,(nn.Linear,nn.Embedding,Conv1D)):
                nn.init.normal_(module.weight,mean=0.,std=.02)
                if getattr(module,'bias',None) is not None:nn.init.zeros_(module.bias)
            elif isinstance(module,nn.LayerNorm):
                nn.init.ones_(module.weight);nn.init.zeros_(module.bias)
        for branch in [model.temporal_llm,model.spatial_llm]:
            branch.blocks.apply(initialize)
            if branch.wpe is not None:branch.wpe.apply(initialize)
            if branch.ln_f is not None:branch.ln_f.apply(initialize)
