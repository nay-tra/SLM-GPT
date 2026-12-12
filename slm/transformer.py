# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

import torch.nn as nn
from slm.attention import MultiHeadAttention


class TransformerBlock(nn.Module):
    def __init__(self,
                embed_dim,
                num_heads,
                block_size,
                ffn_multiplier=4,
                dropout=0.1):
        """
        This implementation uses Pre LayerNorm architecture,
        where Layer Normalization is applied before each sub layer.
        
        Args:
            embed_dim (int)
            num_heads (int)
            block_size (int)
            ffn_multiplier (int, optional):
                Default: 4
            dropout (float, optional):
                Default: 0.1
        """
        super().__init__()
        # normalize the input before applying self attention
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadAttention(
            embed_dim,
            num_heads,
            block_size,
            attn_dropout=dropout,
            proj_dropout=dropout
        )
        # normalize the attention output before applying FFN
        self.norm2 = nn.LayerNorm(embed_dim)
        # position-wise Feed-Forward Network.
        # expands the embedding dimension, applies GELU activation,
        # then projects the hidden representation back to embed_dim
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_multiplier * embed_dim),
            nn.GELU(),
            nn.Linear(ffn_multiplier * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, past_kv=None, use_cache=False):
        """
        Forward pass through the Transformer Block.
        
        Args:
            x (torch.Tensor)
            past_kv (tuple, optional)
            use_cache (bool, optional)
        Returns:
            torch.Tensor
            tuple (optional)
        """
        # apply Pre LayerNorm before self attention
        if use_cache:
            attn_out, present = self.attention(
                self.norm1(x),
                past_kv=past_kv,
                use_cache=True
            )

        else:
            attn_out = self.attention(self.norm1(x))
        # first residual connection:
        # combine original input with attention output
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))

        if use_cache:
            return x, present

        return x
