# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

import random
from datasets import load_dataset

def message(role, content):
    return {
        "role": role,
        "content": content
    }


def convert_corpus(sample):
    role_map = {"user": "user", "gpt": "assistant"}

    return [
        message(role_map[m["from"]], m["value"])
        for m in sample["conversations"]
        if m["from"] in role_map
    ]


def convert_general(sample):
    instruction = sample["instruct"]
    input_text = sample["input"]

    templates = [
        f"{instruction}\n\n{input_text}",
        f"{instruction.removesuffix('.')}: {input_text}",
        f"{instruction}\n{input_text}",
        f'{instruction}\n"{input_text}"',
        f'"{input_text}"\n{instruction}',
    ]

    return [
        message("user", random.choice(templates)),
        message(
            "assistant",
            sample["output"].replace("<|end_of_text|>", "").strip()
        )
    ]


def convert_merged(sample):
    if not sample["output"].strip().endswith((".", "!", "?")):
        return None

    return [
        m
        for m in sample["messages"]
        if not (m["role"] == "system" and m["content"] in ["", "\""])
    ]


def convert_sample(sample):
    if sample.get("conversations") is not None:
        return convert_corpus(sample)

    if sample.get("instruct") is not None:
        return convert_general(sample)

    if sample.get("messages") is not None:
        return convert_merged(sample)

    return None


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


def get_sft_dataset(state=None, is_train=True):
    sft_data = [
        "https://huggingface.co/datasets/Phuc-HugigFace/Vietnamese-SFT-Corpus-V2/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
        *[
        f"https://huggingface.co/datasets/VTSNLP/instruct_general_dataset/resolve/refs%2Fconvert%2Fparquet/default/train/{i:04d}.parquet"
        for i in range(2)
        ],
        "https://huggingface.co/datasets/luongtrungchien-249/Vietnamese-SFT-Merged-2/resolve/refs%2Fconvert%2Fparquet/sft/train/0000.parquet",
        "https://huggingface.co/datasets/luongtrungchien-249/Vietnamese-SFT-Merged-3/resolve/refs%2Fconvert%2Fparquet/sft/train/0000.parquet"
    ]

    sft_val_data = [
        "https://huggingface.co/datasets/Phuc-HugigFace/Vietnamese-SFT-Corpus-V2/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
        "https://huggingface.co/datasets/luongtrungchien-249/Vietnamese-SFT-Merged-2/resolve/refs%2Fconvert%2Fparquet/sft/validation/0000.parquet",
        "https://huggingface.co/datasets/luongtrungchien-249/Vietnamese-SFT-Merged-3/resolve/refs%2Fconvert%2Fparquet/sft/validation/0000.parquet"
    ]

    data = sft_data if is_train else sft_val_data

    dataset = load_dataset(
        "parquet",
        data_files=data,
        split="train",
        streaming=True
    )

    if state is not None:
        dataset.load_state_dict(state)

    for sample in dataset:
        messages = convert_sample(sample)

        if not messages:
            continue

        if any(not m["content"].strip() for m in messages):
            continue

        yield dataset.state_dict(), {"messages": messages}
