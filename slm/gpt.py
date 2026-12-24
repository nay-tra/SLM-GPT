# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

import torch
import torch.nn as nn
import torch.nn.functional as F
from slm.transformer import TransformerBlock

_VOCAB_SIZE_DEFAULT = 38624
_BLOCK_SIZE_DEFAULT = 512
_EMBED_DIM_DEFAULT = 512
_NUM_HEADS_DEFAULT = 8
_NUM_LAYERS_DEFAULT = 8
_FFN_MULTIPLIER_DEFAULT = 4

class Config:
    vocab_size: int = _VOCAB_SIZE_DEFAULT
    block_size: int = _BLOCK_SIZE_DEFAULT
    embed_dim: int = _EMBED_DIM_DEFAULT
    num_heads: int = _NUM_HEADS_DEFAULT
    num_layers: int = _NUM_LAYERS_DEFAULT
    ffn_multiplier: int = _FFN_MULTIPLIER_DEFAULT
    def __init__(
        self,
        vocab_size=None,
        block_size=None,
        embed_dim=None,
        num_heads=None,
        num_layers=None,
        ffn_multiplier=None
    ):
        self.vocab_size = vocab_size if vocab_size is not None else self.vocab_size
        self.block_size = block_size if block_size is not None else self.block_size
        self.embed_dim = embed_dim if embed_dim is not None else self.embed_dim
        self.num_heads = num_heads if num_heads is not None else self.num_heads
        self.num_layers = num_layers if num_layers is not None else self.num_layers
        self.ffn_multiplier = ffn_multiplier if ffn_multiplier is not None else self.ffn_multiplier

class GenerationOutput:
    def __init__(self, tokens, eot_id, eos_id):
        self.tokens = tokens
        self.eot_id = eot_id
        self.eos_id = eos_id

    def endswith_eot(self):
        return self.tokens[:, -1].eq(self.eot_id).all().item()

    def endswith_eos(self):
        return self.tokens[:, -1].eq(self.eos_id).all().item()

    def is_finished(self):
        return self.endswith_eot() or self.endswith_eos()

class GPT(nn.Module):
    def __init__(
        self,
        config: Config
    ):
        """
        Initialize the GPT model.
        
        Args:
            config (slm.gpt.Config)
        """

        super().__init__()

        self.block_size = config.block_size
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_embedding = nn.Embedding(config.block_size, config.embed_dim)
        # stack multiple Transformer blocks to process contextual information
        self.blocks = nn.ModuleList([
            TransformerBlock(
                config.block_size,
                config.embed_dim,
                config.num_heads,
                ffn_multiplier=config.ffn_multiplier
            )
            for _ in range(config.num_layers)
        ])
        self.final_norm = nn.LayerNorm(config.embed_dim)
        # convert hidden states into token prediction scores
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size)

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


    def count_parameters(self, log=True):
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

        if log:
            print(f"Total Parameters: {total:,}")
            print(f"Trainable Parameters: {trainable:,}")
            print(f"Non-trainable Parameters: {total - trainable:,}")

        return {
            "total": total,
            "trainable": trainable,
            "non_trainable": total - trainable
        }


    @torch.inference_mode()
    def generate(
        self,
        idx,
        tokenizer,
        max_new_tokens=512,
        temperature=1.0,
        top_k=None,
        do_sample=False
    ):

        """
        Generate tokens autoregressively.

        Args:
            idx: Input token tensor.
            tokenizer: Tokenizer instance.
            max_new_tokens: Maximum number of new tokens.
                Default: 512
            temperature: Sampling temperature.
                Default: 1.0
            top_k: Number of top tokens to consider.
                Default: None
            do_sample: Whether to use sampling.
                Default: False
        Returns:
            GenerationOutput: Generated tokens and completion status.
        """

        self.eval()

        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if do_sample and temperature <= 0:
            raise ValueError("temperature must be greater than 0")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        past_kvs = None
        cache_len = 0

        for _ in range(max_new_tokens):
            # recompute kv cache when context is full
            if past_kvs is None or cache_len >= self.block_size:
                # only keep the context within the model’s supported context length
                idx_cond = idx[:, -self.block_size:]
                past_kvs = None
                cache_len = idx_cond.size(1)
            else:
                idx_cond = idx[:, -1:]
                cache_len += idx_cond.size(1)

            logits, past_kvs = self(idx_cond, past_kvs=past_kvs, use_cache=True)
            # get the logits at the last position
            logits = logits[:, -1, :]
            if do_sample:
                # temperature
                # controls the randomness when selecting tokens
                # for example: a temperature of 1.0 preserves the original probability distribution,
                # while a temperature of 2.0 makes lower probability tokens more likely to be selected
                # lower values favor higher probability tokens
                logits = logits / temperature
                # top k sampling
                if top_k is not None:
                    top_k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(
                        logits,
                        top_k=top_k,
                        dim=-1
                    )
                    # get the lowest logit value among the top k tokens for each batch
                    # keep the last dimension for broadcasting
                    values = values[..., -1, None]
                    # mask all tokens whose logits are lower than the top k threshold
                    # set their logits to negative infinity so softmax assigns them zero probability
                    logits = logits.masked_fill(
                        logits < values,
                        float("-inf")
                    )
                # convert logits into probabilities
                probs = F.softmax(logits, dim=-1)
                # sample a token from the probability distribution
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                # greedy decoding
                next_token = torch.argmax(
                    logits,
                    dim=-1,
                    keepdim=True
                )

            # append the new token to the sequence
            idx = torch.cat((idx, next_token), dim=1)
            # stop on EOS / EOT
            if next_token.numel() == 1:
                if next_token.item() == tokenizer.get_eos_id():
                    break
                if next_token.item() == tokenizer.get_eot_id():
                    break
            else:
                raise NotImplementedError(
                    "This implementation supports batch size 1 only"
                )

        return GenerationOutput(
            idx,
            tokenizer.get_eot_id(),
            tokenizer.get_eos_id()
        )

    def generate_reply(
        self,
        prompt,
        tokenizer,
        max_new_tokens=512,
        retries=2,
        temperature=1.0,
        top_k=None,
        do_sample=False
    ):
        """
        Generate a text response from the model.

        Args:
            prompt: Input text prompt.
            tokenizer: Tokenizer instance.
            max_new_tokens: Maximum number of tokens to generate.
                Default: 512
            retries: Number of retries if generation is incomplete.
                Default: 2
            temperature: Sampling temperature.
                Default: 1.0
            top_k: Number of top tokens to consider.
                Default: None
            do_sample: Whether to use sampling.
                Default: False
        Returns:
            str: Generated response.
        """

        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if do_sample and temperature <= 0:
            raise ValueError("temperature must be greater than 0")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        ids = tokenizer.encode(prompt)
        device = next(self.parameters()).device
        idx = torch.tensor([ids], dtype=torch.long, device=device)
        # retry if the token is incomplete due to a missing EOT or EOS
        for attempt in range(retries + 1):
            output = self.generate(
                idx,
                tokenizer,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                do_sample=do_sample
            )

            if output.is_finished():
                new_ids = output.tokens[0, len(ids):].tolist()
                return tokenizer.decode(new_ids)

            max_new_tokens = max_new_tokens * 2

        if not output.is_finished():
            print((
                "[ERROR] SLM response exceeded max_new_tokens limit;"
                " consider increasing max_new_tokens or refining the prompt."
                " Please retry."
            ))
            return "Something went wrong: the response hit the token limit. Please try again."
        else:
            new_ids = output.tokens[0, len(ids):].tolist()
            return tokenizer.decode(new_ids)
