# Github: https://github.com/nay-tra/SLM-GPT
# Copyright (c) Tra Nay.

import numpy as np

def save_bin_dataset(x, y, x_path, y_path):
    if not x:
        return

    with open(x_path, "ab") as f:
        np.asarray(x, dtype=np.uint16).tofile(f)

    with open(y_path, "ab") as f:
        np.asarray(y, dtype=np.int32).tofile(f)
