"""Embeds decoded photos with the loaded image model: the one computation behind every scan's embeddings."""

from __future__ import annotations

from typing import Any

from models.remote_models import RemoteEmbedder
from utils.photo_pixels import as_pil, as_processor_image


def embed_photos(model_dict: dict, photos: list, device: str) -> Any:
    """One unit-length row per photo, as a tensor.

    Args:
        model_dict: What ``ModelManager.load_model_only('clip')`` returned
        photos: ``PhotoPixels`` of the decoded photos
        device: Device a local model runs on
    """
    import torch

    model = model_dict['model']
    if isinstance(model, RemoteEmbedder):
        return torch.from_numpy(model.embed_photos(photos))

    preprocess = model_dict['preprocess']
    with torch.no_grad():
        if model_dict.get('backend', 'open_clip') == 'transformers':
            # One photo per call, so that only one full-size Pillow image (made for a transparent
            # colour) exists at a time. SigLIP 2's processor works photo by photo anyway.
            rows = [preprocess(images=[as_processor_image(photo)], return_tensors="pt", padding=True)
                    for photo in photos]
            inputs = {k: torch.cat([row[k] for row in rows]).to(device) for k in rows[0]}
            del rows
            features = model.get_image_features(**inputs)
            if not isinstance(features, torch.Tensor):
                features = features.pooler_output
        else:
            inputs = torch.stack([preprocess(as_pil(photo)) for photo in photos]).to(device)
            if device == 'cuda' and next(model.parameters()).dtype == torch.float16:
                inputs = inputs.half()
            features = model.encode_image(inputs)
        return torch.nn.functional.normalize(features, dim=-1)
