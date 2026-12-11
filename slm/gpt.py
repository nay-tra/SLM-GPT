# Github: https://github.com/nay-tra/SLM-GPT
# Copyright © Tra Nay.

import torch
import torch.nn as nn
import torch.nn.functional as F
from slm.transformer import TransformerBlock

class GPT(nn.Module):
    def __init__(self,
                vocab_size,
                block_size,
                embed_dim=128,
                num_heads=4,
                num_layers=4,
                ffn_multiplier=4):
        """
        Initialize the GPT model.
        
        Args:
            vocab_size (int)
            block_size (int)
            embed_dim (int):
                Default: 128
            num_heads (int):
                Default: 4
            num_layers (int):
                Default: 4
            ffn_multiplier (int):
                Default: 4
        """

        super().__init__()

        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)
        # stack multiple Transformer blocks to process contextual information
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim,
                num_heads,
                block_size,
                ffn_multiplier=ffn_multiplier
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)
        # convert hidden states into token prediction scores
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx, past_kvs=None, use_cache=False):
        """
        Forward pass through the GPT model.
        
        Args:
            idx (torch.Tensor)
            past_kvs (tuple, optional):
                Default: None
            use_cache (bool, optional):
                Default: False
        Returns:
            logits: Prediction scores for each token in the vocabulary
            new_kvs: Updated KV cache if use_cache=True
        """

        B, T = idx.shape
        # get the context length already stored in the KV cache
        past_len = 0

        if past_kvs is not None:
            past_len = past_kvs[0][0].size(-2)
        # ensure the total context length does not exceed the model limit
        if past_len + T > self.block_size:
            raise ValueError("Context length exceeds block_size")
        # continue positional indexing after the cached tokens
        positions = torch.arange(
            past_len,
            past_len + T,
            device=idx.device
        )

        token_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(positions)

        x = token_emb + pos_emb

        new_kvs = []

        for i, block in enumerate(self.blocks):
            past_kv = past_kvs[i] if past_kvs is not None else None

            if use_cache:
                # reuse previous KV cache and collect updated key value pairs
                x, present = block(
                    x,
                    past_kv=past_kv,
                    use_cache=True
                )
                new_kvs.append(present)

            else:
                x = block(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        if use_cache:
            return logits, new_kvs

        return logits

    def count_parameters(self):
        """
        Count and display the model's parameters.
        
        Returns:
            total, trainable, non_trainable
        """

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )

        print(f"Total Parameters: {total:,}")
        print(f"Trainable Parameters: {trainable:,}")
        print(f"Non-trainable Parameters: {total - trainable:,}")

        return {
            "total": total,
            "trainable": trainable,
            "non_trainable": total - trainable
        }
