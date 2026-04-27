import numpy as np
from PIL import Image
from src.model import model, processor, DEVICE
import torch


def get_img_emb(path: str):

    image = Image.open(path).convert("RGB")
    inputs = processor(images=image, return_tensors='pt').to(DEVICE)

    with torch.no_grad():
        emb = model.get_image_features(**inputs)

    emb = emb.pooler_output

    emb = emb / emb.norm(dim=-1, keepdim=True)

    return emb.cpu().numpy().astype("float32")
