# SLM-GPT \- Small Language Model

<p>
  <img src="https://img.shields.io/badge/Python-3.15.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-2.14.1-ee4c2c?logo=pytorch" />
  <img src="https://img.shields.io/badge/Model-SLMGPT-purple" />
  <img src="https://img.shields.io/badge/Status-Experimental-orange" />
  <img src="https://img.shields.io/badge/Purpose-Research%20%26%20Learning-green" />
</p>

\[English\](README.md)\|\[Tiếng Việt\](./README\_VI.md)

SLM-GPT is a Small Language Model (SLM) project based on a GPT-style architecture, developed from scratch to explore, study, and experiment with the process of building a small-scale language model.

&nbsp;

Rather than relying on existing pretrained models as a complete solution, this project focuses on implementing the core components of a language model from the ground up:

- Tokenization and Vocabulary.  
- Text Preprocessing and Dataset Preparation.  
- Token Embedding and Positional Embedding.  
- Transformer Architecture.  
- Multi Head, Self Attention.  
- Feed Forward Network.  
- Pretraining and Supervised Fine Tuning (SFT).  
- Text Generation and Inference.  
- Model Checkpointing and Training Resumption.

> NOTE: This is a personal experimental and educational project. It is not intended to compete with commercial language models or large scale LLMs.

## Model Overview

| Information | Value |
| :---- | :---- |
| Model Name | SLM GPT |
| Model Type | Small Language Model |
| Architecture | Decoder Only Transformer |
| Framework | PyTorch |
| Programming Language | Python |
| Tokenizer | Tokenizers |
| Training Method | Pretraining \+ SFT |
| Training Objective | Causal Language Modeling |
| Primary Language | Vietnamese |
| Model Status | Experimental |

Model Configuration

| Hyperparameter | Value |
| :---- | :---- |
| Vocabulary Size | 38624 |
| Block Size | 512 |
| Embedding Dimension | 512 |
| Attention Heads | 8 |
| Transformer Layers | 8 |
| Parameters | 65M |
| Trainable Parameters | To be updated |

*These values should be updated to match the actual model configuration and checkpoint.*

---

## Important

> The project and its documentation are still under development.