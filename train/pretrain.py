import os
import json
import math
import argparse
import torch
import torch.nn.functional as F
import pandas as pd
from slm.gpt import GPT
from slm.optimizer import pretrain_optimizer
from slm.dataset import get_pretrain_dataset
from slm.tokenizer import LoadTokenizerFromFile
from common.progress import print_progress_bar
from common.log_io import save_metrics


BLOCK_SIZE_DEFAULT = 512
EMBED_DIM_DEFAULT = 512
NUM_HEADS_DEFAULT = 8
NUM_LAYERS_DEFAULT = 8
FFN_MULTIPLIER_DEFAULT = 4

NUM_VAL_SAMPLES_DEFAULT = 20000
BATCH_SIZE_DEFAULT = 16

DEVICE = torch.device( "cuda" if torch.cuda.is_available() else "cpu" )


def count_steps_per_epoch(dataset, tokenizer, block_size, cache_path, batch_size=16):
    total_tokens = 0
    index = 0

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

        steps_per_epoch_state = cache["steps_per_epoch_state"]
        total_tokens = steps_per_epoch_state["total_tokens"]
        index = steps_per_epoch_state["index"]

        dataset.load_state_dict(steps_per_epoch_state["state"])

    for sample in dataset:
        text = sample.get("text", "")

        if not text:
            continue

        total_tokens += len(tokenizer.encode(text)) + 2

        if index % 100 == 0:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(
                       {
                           "steps_per_epoch_state": {
                               "state": dataset.state_dict(),
                               "total_tokens": total_tokens,
                               "index": index
                           }
                       },
                       f,
                       indent=4,
                       ensure_ascii=False
                   )

        print(f"\r+ Count steps per epoch: {index} samples", end="", flush=True)

        index += 1

    num_blocks = max(0, (total_tokens - 1) // block_size)
    steps_per_epoch = math.ceil(num_blocks / batch_size)

    return steps_per_epoch, total_tokens


def get_epoch_batches(dataset, tokenizer, block_size, batch_size=16, state=None):
    buffer = state["buffer"] if state else []
    batch_x, batch_y = [], []

    if state:
        dataset.load_state_dict(state["dataset_state"])

    def process_buffer():
        nonlocal buffer, batch_x, batch_y

        while len(buffer) >= block_size + 1:
            chunk = buffer[:block_size + 1]
            buffer = buffer[block_size:]

            batch_x.append(chunk[:-1])
            batch_y.append(chunk[1:])

            if len(batch_x) == batch_size:

                yield (
                    torch.tensor(batch_x, dtype=torch.long).to(DEVICE),
                    torch.tensor(batch_y, dtype=torch.long).to(DEVICE),
                    {
                        "dataset_state": dataset.state_dict(),
                        "buffer": buffer.copy()
                    }
                )

                batch_x, batch_y = [], []

    yield from process_buffer()

    for sample in dataset:
        text = sample.get("text", "")
        if not text:
            continue

        ids = [tokenizer.get_bos_id()] + tokenizer.encode(text) + [tokenizer.get_eos_id()]
        buffer += ids

        yield from process_buffer()

    if batch_x:
        yield (
            torch.tensor(batch_x, dtype=torch.long).to(DEVICE),
            torch.tensor(batch_y, dtype=torch.long).to(DEVICE),
            {
                "dataset_state": dataset.state_dict(),
                "buffer": []
            }
        )


def get_val_batch(data_ids, block_size, batch_size=16):    
    ix = torch.randint(
        len(data_ids) - block_size,
        (batch_size,),
        device=data_ids.device
    )

    x = torch.stack([
        data_ids[i:i + block_size] for i in ix
    ])
    y = torch.stack([
        data_ids[i + 1:i + block_size + 1] for i in ix
    ])

    return x.to(DEVICE), y.to(DEVICE)


def get_val_samples(num_samples, tokenizer, ids_cache_path):
    val_data_ids = []
    num_s = None

    if os.path.exists(ids_cache_path):
        with open(ids_cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

        num_s= cache["num_samples"]
        val_data_ids = cache["data_ids"]

    if not os.path.exists(ids_cache_path) or num_s != num_samples:
        index = 0
        for sample in get_pretrain_dataset(is_train=False):
            if index > num_samples:
                break
            text = sample.get("text", "")
            val_data_ids += [tokenizer.get_bos_id()] + tokenizer.encode(text) + [tokenizer.get_eos_id()]

            print_progress_bar("Val samples loading", index, num_samples)

            index += 1

        with open(ids_cache_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "num_samples": num_samples,
                    "data_ids": val_data_ids
                },
                f,
                indent=4,
                ensure_ascii=False
            )

    return val_data_ids


def init_working_dir(working_dir):
    logs_dir = os.path.join(working_dir, "logs")
    checkpoint_dir = os.path.join(working_dir, "checkpoint")
    cache_dir = os.path.join(working_dir, ".slm_cache")

    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    return (
        os.path.join(logs_dir, "metrics.csv"),
        os.path.join(checkpoint_dir, "pretrain.pt"),
        os.path.join(cache_dir, "cache.json"),
        os.path.join(cache_dir, "data_cache.json")
    )


def check_next_checkpoint(cache_path, working_dir, checkpoint_path):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

        if "next_train" in cache:
            checkpoint_path = os.path.join(working_dir, "checkpoint", cache["next_train"])

    return checkpoint_path


def sync_metrics(metrics_path, state):
    if os.path.exists(metrics_path) and state is not None:
        step = state["step"]
        df = pd.read_csv(metrics_path)
        df = df[df["step"] <= step]
        df.to_csv(metrics_path, index=False)


def run(args):
    tokenizer = LoadTokenizerFromFile(args.tokenizer_file)
    vocab_size = tokenizer.get_vocab_size()

    print("=> Check working SLM ...", end="")

    metrics_path, checkpoint_path, cache_path, val_data_cache_path = init_working_dir(args.working_dir)    
    checkpoint_path = check_next_checkpoint(cache_path, args.working_dir, checkpoint_path)

    config = {
        "vocab_size": vocab_size,
        "block_size": args.block_size,
        "embed_dim": args.embed_dim,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "ffn_multiplier": args.ffn_multiplier
    } 

    checkpoint = None
    state = None
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )

        config = checkpoint["config"]

    if checkpoint is not None:
        state = checkpoint["state"]

        steps_per_epoch = state["steps_per_epoch"]
        total_tokens = state["total_tokens"]

        num_epochs = state["num_epochs"]
        batch_size = state["batch_size"]

    else:
        steps_per_epoch, total_tokens = count_steps_per_epoch(
            get_pretrain_dataset(),
            tokenizer,
            block_size=config["block_size"],
            cache_path=cache_path,
            batch_size=args.batch_size
        )

        num_epochs = args.epochs
        batch_size = args.batch_size

    total_steps = num_epochs * steps_per_epoch
    # Sync metrics with the checkpoint step
    sync_metrics(metrics_path, state)

    print(f"""\r\
+-------------------------------+
|  SLM is starting pretraining  |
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
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])

    optimizer, scheduler = pretrain_optimizer(model, total_steps=total_steps)

    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    print("=> Dataset loading ...")

    val_data_ids = get_val_samples(args.num_val_samples, tokenizer, val_data_cache_path)
    val_data_ids = torch.tensor(val_data_ids, dtype=torch.long, device=DEVICE)

    dataset = get_pretrain_dataset()

    print("=> Starting training ...")
    model.train()

    step = state["step"] if state is not None else 0
    epoch = state["epoch"] if state is not None else 0
    dataset_state = state["dataset_state"] if state is not None else None

    train_loss_value = 0.0
    val_loss_value = 0.0  

    # Let’s start training
    while True:      
        if epoch >= num_epochs:
            break

        for x, y, data_state in get_epoch_batches(dataset, tokenizer=tokenizer, batch_size=batch_size, block_size=config["block_size"], state=dataset_state):
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, config["vocab_size"]),
                y.reshape(-1)
            )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            scheduler.step()

            train_loss_value = loss.item()          
            step += 1

            if step % 50 == 0:
                # Validation
                model.eval()          
                with torch.no_grad():
                    val_x, val_y = get_val_batch(val_data_ids, config["block_size"], batch_size=batch_size)
                    val_logits = model(val_x)

                    val_loss = F.cross_entropy(
                        val_logits.reshape(-1, config["vocab_size"]),
                        val_y.reshape(-1),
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
                f"\rEpoch: {epoch} | Percent: {percent:.1f}% | Step: {step} | "
                f"Train Loss: {train_loss_value:.4f} | "
                f"Val Loss: {val_loss_value:.4f}",
                end="",
                flush=True
            )

            if step % args.num_save_checkpoint == 0:
                train_name = f"pretrain_{step}.pt"

                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "config": config,
                        "state": {
                            "batch_size": batch_size,
                            "total_tokens": total_tokens,
                            "dataset_state": data_state,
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
        dataset_state = None

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
            "state": {
                "batch_size": batch_size,
                "total_tokens": total_tokens,
                "dataset_state": None,
                "steps_per_epoch": steps_per_epoch,
                "step": step,
                "num_epochs": num_epochs,
                "epoch": epoch,
                "loss": train_loss_value,
                "val_loss": val_loss_value
            }
        },
        os.path.join(args.working_dir, "checkpoint", "SLM_pretrain.pt"),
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

    parser.add_argument("-bs", "--block-size", type=int, default=BLOCK_SIZE_DEFAULT)
    parser.add_argument("-ed", "--embed-dim", type=int, default=EMBED_DIM_DEFAULT)
    parser.add_argument("-nh", "--num-heads", type=int, default=NUM_HEADS_DEFAULT)
    parser.add_argument("-nl", "--num-layers", type=int, default=NUM_LAYERS_DEFAULT)
    parser.add_argument("-fm", "--ffn-multiplier", type=int, default=FFN_MULTIPLIER_DEFAULT)

    parser.add_argument("-tf", "--tokenizer-file", required=True)
    parser.add_argument("-e", "--epochs", type=int, required=True)
    parser.add_argument("-wd", "--working-dir", default="")
    parser.add_argument("-nvs", "--num-val-samples", type=int, default=NUM_VAL_SAMPLES_DEFAULT)
    parser.add_argument("-bts", "--batch-size", type=int, default=BATCH_SIZE_DEFAULT)
    parser.add_argument("-nsc", "--num-save-checkpoint", type=int, default=200)

    args = parser.parse_args()

    assert args.block_size > 64
    assert args.embed_dim > 1
    assert args.num_heads > 1
    assert args.num_layers > 1
    assert args.ffn_multiplier >= 4
    assert args.embed_dim % args.num_heads == 0

    assert args.epochs > 0
    assert args.num_val_samples >= 10
    assert args.batch_size > 1

    run(args)
