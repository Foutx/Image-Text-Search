# Image-Text Search 🔍

![Скриншот 1: Галерея изображений](imgs/1.png)

*Examples of photos in system*

![Скриншот 2: Результаты поиска](imgs/2.png)

*Search results for "landscape"*

A search engine that finds images using text descriptions. Built with CLIP and FAISS.

---

## 📌 How It Works

1. You upload images
2. CLIP converts each image into a vector (embedding)
3. You search with text
4. CLIP converts your query into the same vector space
5. FAISS finds the closest image vectors
6. You get the most relevant images

---

## ⚙️ Tech Stack

| Tool | Purpose |
|------|---------|
| FastAPI | API framework |
| CLIP (OpenAI) | Converts images and text to 512-dimensional vectors |
| FAISS (Facebook) | Finds nearest neighbors in milliseconds |
| PyTorch | Runs CLIP model |
| Pillow | Image processing |

---

## Features ✨

- Search images with natural language
- Upload multiple images at once
- Index persists after server restart
- REST API with Swagger docs

---

## Quick Start 🚀

**Install dependencies:**
```cmd
pip install fastapi uvicorn torch transformers pillow faiss-cpu numpy
```
**Run server:**
```cmd
uvicorn main:app --reload
```

**Open browser:**
http://localhost:8000

---

## API Endpoints 📡

### POST /index
Upload images.

**Request:** multipart/form-data with files

**Response:** `{"indexed": 2}`

### GET /search
Find images by text.

**Parameters:**
- `text` - your search query
- `k` - number of results (default: 3)

**Response:**
```json
{
"query": "forest",
"results": [
  {"image": "photos/forest.jpg", "score": 0.285},
  {"image": "photos/tree.jpg", "score": 0.242}
  ]
}
```

---

## Project Structure 📁
```text
image-text-search/
├── main.py # API endpoints
├── src/
│ ├── model.py # CLIP model loading
│ ├── embeddings.py # Image embedding generation
│ └── search.py # FAISS index and search
```

---

## Notes 📝

- Use English queries (CLIP limitation)
- Scores range from -1 to 1 (higher = more relevant)

---

## Created by Foutx
