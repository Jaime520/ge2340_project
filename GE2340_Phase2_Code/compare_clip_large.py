"""CLIP comparison using large model.
Uses multiple Excel fields to build richer text descriptions.
"""
import csv
from pathlib import Path
from PIL import Image, ImageOps
import torch
from transformers import CLIPModel, CLIPProcessor


def build_text(row):
    """Combine useful Excel fields into one text description."""
    parts = []
    if row.get("Category"):
        parts.append(str(row["Category"]))
    if row.get("Short_Description"):
        parts.append(str(row["Short_Description"]))
    if row.get("Main_Color"):
        parts.append(str(row["Main_Color"]))
    if row.get("Special_Features"):
        parts.append(str(row["Special_Features"]))
    return ", ".join(p for p in parts if p.strip())


def compare(items, cases, text_weight, output):
    model_id = "openai/clip-vit-large-patch14"
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).eval()

    def get_image_emb(path):
        with Image.open(path) as raw:
            photo = ImageOps.exif_transpose(raw).convert("RGB")
            inputs = processor(images=photo, return_tensors="pt")
        with torch.inference_mode():
            out = model.get_image_features(**inputs)
            emb = out.pooler_output if hasattr(out, "pooler_output") else out
            return torch.nn.functional.normalize(emb, dim=-1)

    def get_text_emb(text):
        if not text or not text.strip():
            return None
        inputs = processor(text=[text], return_tensors="pt", truncation=True)
        with torch.inference_mode():
            out = model.get_text_features(**inputs)
            emb = out.pooler_output if hasattr(out, "pooler_output") else out
            return torch.nn.functional.normalize(emb, dim=-1)

    # Encode catalogue
    ids = []
    image_embs = []
    text_embs = []
    for item_id, photo_path, text in items:
        ids.append(item_id)
        image_embs.append(get_image_emb(photo_path))
        text_embs.append(get_text_emb(text))

    gallery_img = torch.cat(image_embs)

    rows = []
    with torch.inference_mode():
        for qpath, qtext, expected in cases:
            q_img = get_image_emb(qpath)
            img_scores = (q_img @ gallery_img.T)[0]

            # Image only ranking
            img_ranked = sorted(zip(ids, img_scores.tolist()), key=lambda x: x[1], reverse=True)

            # Image + text ranking
            mixed_scores = img_scores.clone()
            q_text_emb = get_text_emb(qtext)
            if q_text_emb is not None:
                for i, t_emb in enumerate(text_embs):
                    if t_emb is not None:
                        text_sim = (q_text_emb @ t_emb.T).item()
                        mixed_scores[i] = (1 - text_weight) * img_scores[i] + text_weight * text_sim

            mixed_ranked = sorted(zip(ids, mixed_scores.tolist()), key=lambda x: x[1], reverse=True)

            for method, ranked in [("image_only", img_ranked), ("image_and_text", mixed_ranked)]:
                ranked_ids = [x[0] for x in ranked]
                rank = ranked_ids.index(expected) + 1 if expected in ranked_ids else ""
                top_score = ranked[0][1] if ranked else 0
                rows.append([
                    qpath.name, method, text_weight if method == "image_and_text" else 0,
                    expected,
                    ranked_ids[0] if ranked_ids else "",
                    ranked_ids[1] if len(ranked_ids) > 1 else "",
                    ranked_ids[2] if len(ranked_ids) > 2 else "",
                    rank, round(top_score, 5)
                ])

    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["query", "method", "text_weight", "expected", "top1", "top2", "top3",
                         "expected_rank", "top1_similarity"])
        writer.writerows(rows)
    print(f"CLIP done -> {output}")
