import torch

def bptt_single_step(dh_next: torch.Tensor, h_t: torch.Tensor,
                     h_prev: torch.Tensor, x_t: torch.Tensor,
                     W_hh: torch.Tensor, W_xh: torch.Tensor) -> dict:
    """
    Returns a dictionary with dh_prev, dx, dW_hh, dW_xh and db_h, all with the dtype of dh_next.
    """
    da = dh_next * (1 - h_t.square())
    return {"dh_prev": da @ W_hh, "dx": da @ W_xh, "dW_hh": da.T @ h_prev, "dW_xh": da.T @ x_t, "db_h": da.sum(dim=0)}