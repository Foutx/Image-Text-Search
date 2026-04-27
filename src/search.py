import faiss
import numpy as np
import torch
import pickle
from src.model import model, processor, DEVICE


index = None
valid_paths = []
PATHS_FILE = "paths.pkl"


def build_index(embeddings, paths):

    global index, valid_paths

    embeddings_matrix = np.vstack(embeddings)

    index = faiss.IndexFlatIP(512)
    index.add(embeddings_matrix)

    faiss.write_index(index, "index.faiss")

    valid_paths = paths

    with open(PATHS_FILE, "wb") as f:
        pickle.dump(valid_paths, f)


def load_index():

    global index, valid_paths

    index = faiss.read_index("index.faiss")

    try:

        with open(PATHS_FILE, "rb") as f:
            valid_paths = pickle.load(f)

    except FileNotFoundError:
        valid_paths = []


def search_img(text: str, K: int = 3):
    
    global index, valid_paths
    
    if index is None:
        try:
            load_index()
        except:
            pass
    
    if index is None or len(valid_paths) == 0:
        return np.array([[]]), np.array([[]])
    
    K = min(K, len(valid_paths))
    
    inputs = processor(text=text, return_tensors='pt').to(DEVICE)
    
    with torch.no_grad():
        output = model.get_text_features(**inputs)
    
    output = output.pooler_output
    output = output / output.norm(dim=-1, keepdim=True)
    output = output.cpu().numpy().astype("float32")
    
    scores, indices = index.search(output, k=K)
    
    return scores, indices

def get_valid_paths():
    global valid_paths
    return valid_paths