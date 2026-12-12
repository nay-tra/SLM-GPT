# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

import torch
from torch.utils.data import Dataset
from datasets import load_dataset


def get_pretrain_dataset(is_train: bool = True):
    """
    Load the Vietnamese pretraining dataset.

    Args:
        is_train (bool):
            True  -> Load training dataset.
            False -> Load validation dataset.
    Returns:
        IterableDataset: Streaming dataset.
    """

    base_url = (
        "https://huggingface.co/datasets/"
        "VTSNLP/vietnamese_curated_dataset/"
        "resolve/refs%2Fconvert%2Fparquet/"
        "default/train"
    )

    train_shards = range(21)
    val_shards = [60]

    selected_shards = train_shards if is_train else val_shards

    data_files = [
        f"{base_url}/{shard:04d}.parquet"
        for shard in selected_shards
    ]

    dataset = load_dataset(
        path="parquet",
        data_files=data_files,
        split="train",
        streaming=True,
    )

    return dataset


def get_sft_dataset():
    train_data = "https://huggingface.co/datasets/Phuc-HugigFace/Vietnamese-SFT-Corpus-V2/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"

    return load_dataset(
        "parquet",
        data_files=train_data,
        split="train",
        streaming=True
   )
