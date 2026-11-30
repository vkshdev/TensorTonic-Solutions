import torch

def rmsnorm(x: torch.Tensor, g: torch.Tensor, epsilon: float) -> torch.Tensor:
    """
    Returns the RMS-normalized tensor with the same shape and dtype as x.
    """
    x_float = x.float()
    g_float = g.float()
    rms = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + epsilon)
    out = x_float * rms
    out = out * g_float
    return out.to(x.dtype)