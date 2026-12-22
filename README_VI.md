# SLM-GPT \- Small Language Model

<p>
  <img src="https://img.shields.io/badge/Python-3.15.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-2.14.1-ee4c2c?logo=pytorch" />
  <img src="https://img.shields.io/badge/Model-SLMGPT-purple" />
  <img src="https://img.shields.io/badge/Status-Experimental-orange" />
  <img src="https://img.shields.io/badge/Purpose-Research%20%26%20Learning-green" />
</p>

\[English\](README.md)\|\[Tiếng Việt\](./README\_VI.md)

SLM-GPT là một dự án Small Language Model (SLM) dùng kiến trúc theo phong cách GPT, được phát triển từ đầu với mục tiêu tìm hiểu, nghiên cứu và thử nghiệm quy trình xây dựng một mô hình ngôn ngữ lớn thu nhỏ (Small Language Model). <br><br> Thay vì sử dụng các mô hình pretrained có sẵn như một giải pháp hoàn chỉnh, dự án tập trung vào việc tự triển khai những thành phần cốt lõi của một mô hình ngôn ngữ:

&nbsp;

- Tokenization và Vocabulary.  
- Text Preprocessing và Dataset Preparation.  
- Token Embedding và Positional Embedding.  
- Transformer Architecture.  
- Multi Head, Self Attention.  
- Feed Forward Network.  
- Pretraining và Supervised Fine Tuning (SFT).  
- Text Generation và Inference.  
- Model Checkpoint và Training Resume.

> NOTE: Đây là dự án thử nghiệm và học tập cá nhân (Experimental / Educational Project), không đặt mục tiêu cạnh tranh với các mô hình ngôn ngữ thương mại hoặc những LLM quy mô lớn.

## Model Overview

| Thông tin | Giá trị |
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

## Model Configuration

| Hyperparameter | Value |
| :---- | :---- |
| Vocabulary Size | 38624 |
| Block Size | 512 |
| Embedding Dimension | 512 |
| Attention Heads | 8 |
| Transformer Layers | 8 |
| Parameters | 65M |
| Trainable Parameters | Updating |

*Các giá trị cần được cập nhật theo checkpoint và cấu hình model thực tế.*

---

## Important

> Trạng thái dự án và tài liệu vẫn đang trong giai đoạn phát triển.