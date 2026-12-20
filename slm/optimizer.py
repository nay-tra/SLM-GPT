# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

import torch

def pretrain_optimizer(model, total_steps):
    # use 3% of the total training steps for learning rate warmup
    warmup_steps = max(1, int(0.03 * total_steps))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        # peak learning rate used during SFT
        lr=1e-3,
        # AdamW beta coefficients:
        # beta1 = 0.9: exponential decay rate for the first moment
        # beta2 = 0.95: exponential decay rate for the second moment
        betas=(0.9, 0.95),
        # weight decay coefficient for regularization
        weight_decay=0.1
    )

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            # linearly increase lr from 1% to 100% of the base lr
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=warmup_steps
            ),
            # gradually decrease lr using cosine annealing
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                # number of steps for cosine decay
                T_max=total_steps - warmup_steps,
                # minimum learning rate at the end of training
                eta_min=1e-4
            ),
        ],
        # switch from warmup to cosine annealing after warmup_steps
        milestones=[warmup_steps],
    )

    return optimizer, scheduler


def sft_train_optimizer(model, total_steps):
    # use 3% of the total training steps for learning rate warmup
    warmup_steps = max(1, int(0.03 * total_steps))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        # peak learning rate used during SFT
        lr=2e-5,
        # AdamW beta coefficients:
        # beta1 = 0.9: exponential decay rate for the first moment
        # beta2 = 0.95: exponential decay rate for the second moment
        betas=(0.9, 0.95),
        # weight decay coefficient for regularization
        weight_decay=0.0
    )

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[
            # linearly increase lr from 1% to 100% of the base lr
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=warmup_steps
            ),
            # gradually decrease lr using cosine annealing
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                # number of steps for cosine decay
                T_max=max(1, total_steps - warmup_steps),
                # minimum learning rate at the end of training
                eta_min=2e-5 * 0.1
            ),
        ],
        # switch from warmup to cosine annealing after warmup_steps
        milestones=[warmup_steps],
    )

    return optimizer, scheduler
