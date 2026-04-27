from fastapi import FastAPI, UploadFile, File
import os
from typing import List

from src.embeddings import get_img_emb
from src.search import build_index, search_img, load_index, get_valid_paths


app = FastAPI()

os.makedirs("photos", exist_ok=True)

try:
    load_index()
except Exception:
    pass


@app.post("/index")
async def index_images(files: List[UploadFile] = File(...)):

    paths = []
    embeddings = []

    for file in files:
        path = f"photos/{file.filename}"

        with open(path, "wb") as f:
            f.write(await file.read())

        try:
            emb = get_img_emb(path)
            embeddings.append(emb)
            paths.append(path)

        except Exception as e:
            print(f"Error with {file.filename}: {e}")

    build_index(embeddings, paths)

    return {"indexed": len(paths)}


@app.get("/search")
def search(text: str, k: int = 3):
    scores, indices = search_img(text, k)

    results = []
    valid_paths = get_valid_paths()

    if len(scores) > 0 and len(scores[0]) > 0: 
        for idx, score in zip(indices[0], scores[0]):
            if idx < len(valid_paths): 
                results.append({
                    "image": valid_paths[idx],
                    "score": float(score)
                })
    
    return {"query": text, "results": results}