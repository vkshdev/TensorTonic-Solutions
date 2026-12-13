import torch

def bert_fine_tuning_step(hidden_states: torch.Tensor, labels: torch.Tensor,
                          classifier_W: torch.Tensor, classifier_b: torch.Tensor,
                          learning_rate: float) -> dict:
    """
    Returns new_classifier_W and new_classifier_b with the shapes of classifier_W and classifier_b and the dtype of hidden_states, and loss measured before the update as a 0-dimensional tensor with the dtype of hidden_states or a Python float.
    """
    cls_states = hidden_states[:, 0, :]
    logits = cls_states @ classifier_W + classifier_b
    log_probs = torch.log_softmax(logits, dim=1)
    probs = torch.exp(log_probs)
    batch_size = labels.shape[0]
    num_classes = classifier_b.shape[0]
    loss = -log_probs[torch.arange(batch_size, device=labels.device),
        labels].mean()
    grad_logits = probs - torch.nn.functional.one_hot(
        labels,
        num_classes=num_classes).to(probs.dtype)
    grad_logits = grad_logits / batch_size
    grad_W = cls_states.T @ grad_logits
    grad_b = grad_logits.sum(dim=0)

    new_classifier_W = (classifier_W - learning_rate * grad_W)
    new_classifier_b = (classifier_b - learning_rate * grad_b)
    return {"new_classifier_W": new_classifier_W,
        "new_classifier_b": new_classifier_b,
        "loss": loss,}