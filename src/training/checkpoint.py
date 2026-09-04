"""Phase 8 checkpoint save/load utilities.

Plain `torch.save(model.state_dict(), ...)` per model, plus a matching
loader, so Phase 9 can reload trained weights into a freshly constructed
model instead of starting from a random initialization.
"""
import os

import torch

RGCN_CHECKPOINT_FILENAME = "rgcn_state.pt"
PREDICTION_HEAD_CHECKPOINT_FILENAME = "prediction_head_state.pt"
DEFAULT_CHECKPOINT_DIR = "data/checkpoints"


def save_checkpoint(rgcn_model, prediction_head, checkpoint_dir=DEFAULT_CHECKPOINT_DIR):
    """Save both models' state_dicts into `checkpoint_dir`.

    Returns:
        (rgcn_path, prediction_head_path)
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    rgcn_path = os.path.join(checkpoint_dir, RGCN_CHECKPOINT_FILENAME)
    prediction_head_path = os.path.join(checkpoint_dir, PREDICTION_HEAD_CHECKPOINT_FILENAME)

    torch.save(rgcn_model.state_dict(), rgcn_path)
    torch.save(prediction_head.state_dict(), prediction_head_path)

    return rgcn_path, prediction_head_path


def load_checkpoint(rgcn_model, prediction_head, checkpoint_dir=DEFAULT_CHECKPOINT_DIR):
    """Load saved state_dicts into `rgcn_model` / `prediction_head`, in place.

    Args:
        rgcn_model: an RGCNModel already constructed with the same
            architecture (relations, dims, num_layers) the checkpoint was
            trained with - this restores weights only, not architecture.
        prediction_head: an IntentProjectionHead, same constraint.
        checkpoint_dir: directory containing rgcn_state.pt /
            prediction_head_state.pt.

    Returns:
        (rgcn_model, prediction_head), for convenient chaining.
    """
    rgcn_path = os.path.join(checkpoint_dir, RGCN_CHECKPOINT_FILENAME)
    prediction_head_path = os.path.join(checkpoint_dir, PREDICTION_HEAD_CHECKPOINT_FILENAME)

    rgcn_model.load_state_dict(torch.load(rgcn_path, map_location="cpu"))
    prediction_head.load_state_dict(torch.load(prediction_head_path, map_location="cpu"))

    return rgcn_model, prediction_head
