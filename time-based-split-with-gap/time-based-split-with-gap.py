import numpy as np

def time_based_split(timestamps: list, train_end: int, gap: int, val_end: int) -> dict:
    """
    Returns a dictionary with train_idx and val_idx as sorted integer NumPy arrays.
    """
    timestamps = np.array(timestamps)
    idx = np.arange(len(timestamps))
    train_mask = timestamps < train_end
    val_mask = (timestamps >= train_end + gap) & (timestamps < val_end)
    return {"train_idx": idx[train_mask],
        "val_idx": idx[val_mask]}
