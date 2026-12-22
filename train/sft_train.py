# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

import os
import json
import argparse
import math
import torch
import numpy as np
import torch.nn.functional as F
from slm.tokenizer import LoadTokenizerFromFile
from slm.gpt import GPT
from slm.optimizer import sft_train_optimizer
from slm.dataset import get_sft_dataset
from common.bin_io import save_bin_dataset
from common.log_io import save_metrics, sync_metrics
from torch.utils.data import Dataset, DataLoader, Sampler

BATCH_SIZE_DEFAULT = 16

DEVICE = torch.device( "cuda" if torch.cuda.is_available() else "cpu" )


class BinDataset(Dataset):
    def __init__(self, datasets_path, block_size, x_dtype=np.uint16, y_dtype=np.int32):
        self.x_path, self.y_path = datasets_path
        self.block_size = block_size
        self.x_dtype = x_dtype
        self.y_dtype = y_dtype

        self.n_tokens = os.path.getsize(self.x_path) // np.dtype(x_dtype).itemsize
        self.n_chunks = self.n_tokens // (block_size + 1)
        self.x_data = None
        self.y_data = None

    def __len__(self):
        return self.n_chunks

    def total_tokens(self):
        return self.n_tokens

    def __getitem__(self, i):
        if self.x_data is None:
            self.x_data = np.memmap(self.x_path, dtype=self.x_dtype, mode="r")
            self.y_data = np.memmap(self.y_path, dtype=self.y_dtype, mode="r")

        seq_len = self.block_size + 1
        s = i * seq_len
        x_chunk = torch.from_numpy(self.x_data[s : s + seq_len].astype(np.int64))
        y_chunk = torch.from_numpy(self.y_data[s : s + seq_len].astype(np.int64))

        return x_chunk[:-1], y_chunk[1:]

def encode_conv(samples, tokenizer):
    ids, labels = [tokenizer.get_bos_id()], [-100]
    for m in samples:
        role = m["role"]
        content = tokenizer.encode(m["content"])
        eot = [tokenizer.get_eot_id()]

        if role == "system":
            head = [tokenizer.get_system_id()]
            body = head + content + eot
            ids += body
            labels += [-100] * len(body)
        elif role == "user":
            head = [tokenizer.get_user_id()]
            body = head + content + eot
            ids += body
            labels += [-100] * len(body)
        else:
            head = [tokenizer.get_assistant_id()]
            body = content + eot
            ids += head + body
            labels += [-100] + body

    return ids, labels


def encode_dataset(
        dataset,
        tokenizer,
        block_size,
        cache_path,
        datasets_path,
        index,
        v):
    x, y = [], []

    x_path, y_path = datasets_path

    i = index
    for state, sample in dataset:
        if sample["messages"] is None:
            continue
        xs, ys = encode_conv(sample["messages"], tokenizer)

        if len(xs) > block_size:
            continue

        n = block_size + 1 - len(xs)
        xs += [tokenizer.get_eos_id()] * n
        ys += [-100] * n

        x += xs
        y += ys

        i += 1

        if i % 300 == 0:
            save_bin_dataset(x, y, x_path, y_path)

            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(
                       {
                           "v": v,
                           "state": state,
                           "index": i
                       },
                       f,
                       indent=4,
                       ensure_ascii=False
                )

            x = []
            y = []

        print(f"\r+ Count encode datasets: {i} samples", end="", flush=True)

    save_bin_dataset(x, y, x_path, y_path)

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(
               {
                   "v": "val",
                   "state": None,
                   "index": 0
               },
               f,
               indent=4,
               ensure_ascii=False
        )

    return BinDataset(datasets_path, block_size=block_size)


class StatefulSampler(Sampler):
    def __init__(self, dataset):
        self.dataset = dataset
        self.generator = torch.Generator()
        self.generator.manual_seed(42)

        self.indices = torch.randperm(
            len(dataset), generator=self.generator
        ).tolist()

        self.position = 0
        self.epoch = 0

    def __iter__(self):
        # if the previous epoch has completed
        if self.position >= len(self.indices):
            self.epoch += 1
            self.indices = torch.randperm(
                len(self.dataset),
                generator=self.generator
            ).tolist()
            self.position = 0

        # do not update position when yielding
        # DataLoader may prefetch multiple batches ahead
        return iter(self.indices[self.position:])

    def __len__(self):
        return len(self.dataset) - self.position

    def commit(self, batch_size):
        # only update after the batch finishes training
        self.position += batch_size

    def state_dict(self):
        return {
            "indices": self.indices,
            "position": self.position,
            "epoch": self.epoch,
            "generator_state": self.generator.get_state()
        }

    def load_state_dict(self, state):
        self.indices = state["indices"]
        self.position = state["position"]
        self.epoch = state["epoch"]
        self.generator.set_state(state["generator_state"])


def init_working_dir(working_dir):
    logs_dir = os.path.join(working_dir, "logs")
    checkpoint_dir = os.path.join(working_dir, "checkpoint")
    cache_dir = os.path.join(working_dir, ".slm_cache")
    datasets_dir = os.path.join(working_dir, "datasets")

    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(datasets_dir, exist_ok=True)

    return (
        os.path.join(logs_dir, "sft_metrics.csv"),
        os.path.join(cache_dir, "sft_cache.json"),
        (
            os.path.join(datasets_dir, "sft_x_data.bin"),
            os.path.join(datasets_dir, "sft_y_data.bin")
        ),
        (
            os.path.join(datasets_dir, "sft_x_val_data.bin"),
            os.path.join(datasets_dir, "sft_y_val_data.bin")
        )
    )


def check_next_checkpoint(cache_path, working_dir, checkpoint_path):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

        if "next_train" in cache:
            checkpoint_path = os.path.join(working_dir, "checkpoint", cache["next_train"])

    return checkpoint_path


def run(args):
    tokenizer = LoadTokenizerFromFile(args.tokenizer_file)
    vocab_size = tokenizer.get_vocab_size()

    print("=> Check working SLM ...", end="")

    metrics_path, cache_path, sft_dataset_path, sft_val_dataset_path = init_working_dir(args.working_dir)    
    checkpoint_path = check_next_checkpoint(cache_path, args.working_dir, args.checkpoint)

    if not os.path.exists(checkpoint_path):
        raise ValueError(f"Checkpoint file is not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]
    state = checkpoint["state"]

    if "version" in state and state["version"] == "sft_train":
        ds = BinDataset(
            datasets_path=sft_dataset_path,
            block_size=config["block_size"]
        )

        ds_val = BinDataset(
            datasets_path=sft_val_dataset_path,
            block_size=config["block_size"]
        )

        steps_per_epoch = state["steps_per_epoch"]
        total_tokens = state["total_tokens"]

        num_epochs = state["num_epochs"]
        batch_size = state["batch_size"]

    else:
        dataset_state = None
        index = 0
        v = "train"
        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                cache = json.load(f)

            dataset_state = cache["state"]
            index = cache["index"]
            v = cache["v"]

        if v == "train":
            ds = encode_dataset(
                get_sft_dataset(dataset_state),
                tokenizer,
                block_size=config["block_size"],
                cache_path=cache_path,
                datasets_path=sft_dataset_path,
                index=index,
                v="train"
            )

        ds_val = encode_dataset(
            get_sft_dataset(dataset_state, is_train=False),
            tokenizer,
            block_size=config["block_size"],
            cache_path=cache_path,
            datasets_path=sft_val_dataset_path,
            index=index,
            v="val"
        )

        num_epochs = args.epochs
        batch_size = args.batch_size
        total_tokens = ds.total_tokens()
        steps_per_epoch = math.ceil(len(ds) / batch_size)

    total_steps = num_epochs * steps_per_epoch
    # Sync metrics with the checkpoint step
    sync_metrics(metrics_path, state)

    print(f"""\r\
+-------------------------------+
| SLM is starting SFT training  |
+-------------------------------+
 Vocab size    : {config["vocab_size"]}
 Block size    : {config["block_size"]}
 Embed dim     : {config["embed_dim"]}
 Num heads     : {config["num_heads"]}
 Num layers    : {config["num_layers"]}
 FFN multiplier: {config["ffn_multiplier"]}
+-------------------------------+
 Batch size    : {batch_size}
 Total tokens  : {total_tokens}
 Total epochs  : {num_epochs}
 Total steps   : {total_steps}
+-------------------------------+""")

    print("=> Creating GPT ...")

    model = GPT(**config)
    model.to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    optimizer, scheduler = sft_train_optimizer(model, total_steps=total_steps)

    if "version" in state and state["version"] == "sft_train":
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    print("=> Dataset loading ...")

    sampler = StatefulSampler(ds)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=True
    )

    dl_val = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=True
    )

    print("=> Starting training ...")
    model.train()

    step = state["step"] if state["version"] == "sft_train" else 0
    epoch = state["epoch"] if state["version"] == "sft_train" else 0
    sampler_state = state["sampler_state"] if state["version"] == "sft_train" else None

    if sampler_state is not None:
        sampler.load_state_dict(sampler_state)

    train_loss_value = 0.0
    val_loss_value = 0.0  

    # Let’s start training
    while True:      
        if epoch >= num_epochs:
            break

        for x, y in dl:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, vocab_size),
                y.reshape(-1),
                ignore_index=-100
            )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)

            optimizer.step()
            scheduler.step()

            sampler.commit(len(x))
            train_loss_value = loss.item()          
            step += 1

            if step % 50 == 0:
                # Validation
                model.eval()          
                with torch.no_grad():
                    val_x, val_y = next(iter(dl_val))
                    val_logits = model(val_x)

                    val_loss = F.cross_entropy(
                        val_logits.reshape(-1, vocab_size),
                        val_y.reshape(-1),
                        ignore_index=-100
                    )

                    val_loss_value = val_loss.item()

                save_metrics(
                    metrics_path,
                    step,
                    loss.item(),
                    val_loss.item(),
                    optimizer.param_groups[0]["lr"]
                )
                #Training
                model.train()

            percent = step / total_steps * 100
            print(
                f"\rEpoch: {epoch} | Percent: {percent:.1f} | Step: {step} | "
                f"Train Loss: {train_loss_value:.4f} | "
                f"Val Loss: {val_loss_value:.4f}",
                end="",
                flush=True
            )

            if step % args.num_save_checkpoint == 0:
                train_name = f"sft_train_{step}.pt"

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "config": config,
                        "state": {
                            "version": "sft_train",
                            "batch_size": batch_size,
                            "total_tokens": total_tokens,
                            "sampler_state": sampler.state_dict(),
                            "steps_per_epoch": steps_per_epoch,
                            "step": step,
                            "num_epochs": num_epochs,
                            "epoch": epoch,
                            "loss": train_loss_value,
                            "val_loss": val_loss_value
                        }
                    },
                    os.path.join(args.working_dir, "checkpoint", train_name)
                )

                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "next_train": train_name,
                        },
                        f,
                        indent=4,
                        ensure_ascii=False
                    )
        epoch += 1

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
            "state": {
                "version": "pretrain",
                "batch_size": batch_size,
                "total_tokens": total_tokens,
                "sampler_state": None,
                "steps_per_epoch": steps_per_epoch,
                "step": step,
                "num_epochs": num_epochs,
                "epoch": epoch,
                "loss": train_loss_value,
                "val_loss": val_loss_value
            }
        },
        os.path.join(args.working_dir, "checkpoint", "SLM_sft_train.pt"),
    )

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print(f"""\n\
================================
     Pretraining completed
================================
Total params : {total_params}
================================""")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("-tf", "--tokenizer-file", required=True)
    parser.add_argument("-c", "--checkpoint", required=True)
    parser.add_argument("-e", "--epochs", type=int, required=True)
    parser.add_argument("-wd", "--working-dir", default="")
    parser.add_argument("-bts", "--batch-size", type=int, default=BATCH_SIZE_DEFAULT)
    parser.add_argument("-nsc", "--num-save-checkpoint", type=int, default=200)

    args = parser.parse_args()

    run(args)
