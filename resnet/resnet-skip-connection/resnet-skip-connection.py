import torch

def compute_gradient_without_skip(gradients_F: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    result = x.clone()
    for jacobian in gradients_F:
        result = result @ jacobian
    return result

def compute_gradient_with_skip(gradients_F: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    result = x.clone()
    for jacobian in gradients_F:
        result = result + result @ jacobian
    return result