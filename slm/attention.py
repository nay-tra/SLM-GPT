# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        block_size: int,
        embed_dim: int,
        num_heads: int,
        attn_dropout: float = 0.1,
        proj_dropout: float = 0.1
    ):
        """
        Multi Head Self Attention with KV Cache.
        
        Args:
            block_size (int)
            embed_dim (int)
            num_heads (int)
            attn_dropout (float, optional): default 0.1
            proj_dropout (float, optional): default: 0.1
        """
        super().__init__()
        # ensure that embedding dimension can be evenly divided into heads
        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        # calculate the dimension of each attention head
        self.head_dim = embed_dim // num_heads
        self.block_size = block_size
        # dropout applied to attention weights during training
        self.attn_dropout = nn.Dropout(attn_dropout)
        # project input embeddings into Query, Key, and Value simultaneously
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        # dropout applied after the output projection
        self.proj_dropout = nn.Dropout(proj_dropout)

    def forward(self, x, past_kv=None, use_cache=False):
        """
        Forward pass of Multi-Head Self-Attention.
        
        Args:
            x (torch.Tensor):
                Input tensor with shape (B, T, C)
                B: Batch size
                T: Sequence length
                C: Embedding dimension
            past_kv (tuple, optional):
                Previously cached Key and Value tensors
                Default: None
            use_cache (bool, optional):
                Default: False
        """

        B, T, C = x.shape
        H = self.num_heads
        D = self.head_dim
        # project input into query, key, and value
        qkv = self.qkv(x)
        # split the projected tensor into three separate tensors
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, H, D).transpose(1, 2)
        k = k.view(B, T, H, D).transpose(1, 2)
        v = v.view(B, T, H, D).transpose(1, 2)

        if past_kv is not None:
            # current implementation supports only one new token
            # when using an existing KV cache
            if T != 1:
                raise ValueError("KV cache currently supports one new token")

            past_k, past_v = past_kv
            # concatenate previous and new Key tensors along sequence dimension
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        # ensure that the total context length does not exceed block_size
        if k.size(-2) > self.block_size:
            raise ValueError("Context length exceeded")

        present = (k, v) if use_cache else None

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=(past_kv is None)
        )
        # restore the original tensor layout
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, C)
        out = self.proj(out)
        out = self.proj_dropout(out)

        if use_cache:
            return out, present

        return out
