# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

import torch


def pretrain_optimizer(model, total_steps):
    warmup_steps = max(1, int(0.03 * total_steps))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.95),
        weight_decay=0.1
    )

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=warmup_steps
            ),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_steps - warmup_steps, eta_min=1e-4
            ),
        ],
        milestones=[warmup_steps],
    )

    return optimizer, scheduler
