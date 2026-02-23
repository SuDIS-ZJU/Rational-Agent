import json
import shutil
import torch
import os
import torch.nn.functional as F
from PIL import Image
import chromadb
from transformers import AutoModel, AutoProcessor
import numpy as np
from tqdm import tqdm
from typing import List, Union

DATA_PATH = "./data/db_qwensmall.jsonl"
IMAGE_ROOT = "./data/MAT/"
LOCAL_MODEL_PATH = "./siglip2-giant-opt-patch16-384"
DB_PATH = "./db/chroma_siglip2_giant_db"
# SIMILARITY_THRESHOLD = 0.95
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SigLIP2Embedder:
    def __init__(self, model_path, device):
        print(f"Loading SigLIP 2 Giant: {model_path} ...")

        self.processor = AutoProcessor.from_pretrained(model_path)

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
            trust_remote_code=True
        ).eval()

        if not hasattr(self.model, "hf_device_map"):
            self.model.to(device)
            
        self.device = self.model.device
        self.dtype = dtype

    def get_joint_embedding(self, text: str, image_paths: Union[str, List[str]] = None) -> list:

        valid_images = []
        path_list = []
        
        if isinstance(image_paths, str) and image_paths:
            path_list = [p.strip() for p in image_paths.split(';') if p.strip()]
        elif isinstance(image_paths, list):
            path_list = image_paths

        for p in path_list:
            if os.path.exists(p):
                try:
                    img = Image.open(p).convert("RGB")
                    valid_images.append(img)
                except Exception:
                    print("warning: error!")

        with torch.no_grad():
            text_inputs = self.processor(text=[text], return_tensors="pt", padding="max_length", truncation=True)
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            
            text_features = self.model.get_text_features(**text_inputs)
            
            text_features = F.normalize(text_features, p=2, dim=-1)

            if valid_images:
                image_inputs = self.processor(images=valid_images, return_tensors="pt")
                image_inputs = {k: v.to(self.device).to(self.dtype) for k, v in image_inputs.items()}

                img_feats = self.model.get_image_features(**image_inputs)

                avg_image_feature = torch.mean(img_feats, dim=0, keepdim=True)

                avg_image_feature = F.normalize(avg_image_feature, p=2, dim=-1)
            else:
                avg_image_feature = torch.zeros_like(text_features)

            joint_vector = torch.cat((text_features, avg_image_feature), dim=1)

        return joint_vector.float().cpu().numpy()[0].tolist()

embedder = SigLIP2Embedder(LOCAL_MODEL_PATH, DEVICE)

if os.path.exists(DB_PATH):
    print(f"Legacy database detected at {DB_PATH}. Removing to rebuild...")
    shutil.rmtree(DB_PATH)

chromadb_client = chromadb.PersistentClient(path=DB_PATH)
collection = chromadb_client.get_or_create_collection(
    name="multimodal_cache",
    metadata={"hnsw:space": "cosine"}
)

def build_cache():
    if collection.count() > 0:
        print("Database is ready.")
        return

    print("Building index (SigLIP 2 Giant)...")
    
    ids, embeddings, documents, metadatas = [], [], [], []
    
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    for line in tqdm(lines, desc="Processing"):
        try:
            item = json.loads(line.strip())
            item_id = item.get("id")
            text = item.get("task_description", "")

            raw_attachment = item.get("attachment_path", "")
            abs_paths_list = []
            if raw_attachment:
                rel_paths = raw_attachment.split(';')
                for rel in rel_paths:
                    clean_rel = rel.strip().lstrip('/')
                    if clean_rel:
                        full_path = os.path.join(IMAGE_ROOT, clean_rel)
                        abs_paths_list.append(full_path)
            
            final_abs_path_str = "; ".join(abs_paths_list)
            if not text: continue

            vector = embedder.get_joint_embedding(text, abs_paths_list)
            
            ids.append(item_id)
            embeddings.append(vector)
            documents.append(text)
            metadatas.append({"attachment_path": final_abs_path_str})
            
        except Exception as e:
            print(f"Error skipping line: {e}")
            continue

    batch_size = 50 
    print("Writing to ChromaDB...")
    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i : i+batch_size],
            embeddings=embeddings[i : i+batch_size],
            documents=documents[i : i+batch_size],
            metadatas=metadatas[i : i+batch_size]
        )
    print("Indexing complete!")

build_cache()
