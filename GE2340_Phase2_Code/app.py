"""Lost-and-Found Web Demo
- Separate input fields matching Excel columns
- English UI
- Max 3 results
- Low score -> No Match
- CLIP large, GPU if available, model loaded once
"""
from pathlib import Path
from flask import Flask, render_template, request
import pandas as pd
from PIL import Image, ImageOps
import torch
from transformers import CLIPModel, CLIPProcessor
import io
import base64

app = Flask(__name__)
BASE = Path(__file__).parent
CATALOGUE_XLSX = BASE / "Catalogue_With_Front_And_Back.xlsx"
PHOTO_DIR = BASE / "catalogue"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(DEVICE).eval()

THRESHOLD = 0.45  # adjust if needed

def encode_image(source):
    if isinstance(source, (str, Path)):
        img = Image.open(source)
    else:
        img = Image.open(io.BytesIO(source))
    img = ImageOps.exif_transpose(img).convert("RGB")
    inputs = processor(images=img, return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        out = model.get_image_features(**inputs)
        emb = getattr(out, "pooler_output", out)
        return torch.nn.functional.normalize(emb, dim=-1)

def encode_text(text):
    if not text or not str(text).strip():
        return None
    inputs = processor(text=[str(text)], return_tensors="pt", truncation=True).to(DEVICE)
    with torch.inference_mode():
        out = model.get_text_features(**inputs)
        emb = getattr(out, "pooler_output", out)
        return torch.nn.functional.normalize(emb, dim=-1)

def to_b64(path):
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((180, 180))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=75)
            return base64.b64encode(buf.getvalue()).decode()
    except:
        return ""

def load_catalogue():
    if not CATALOGUE_XLSX.exists():
        return []
    df = pd.read_excel(CATALOGUE_XLSX)
    items = []
    for _, r in df.iterrows():
        photo = str(r.get("Catalogue_Photo_Filename", ""))
        path = PHOTO_DIR / photo
        if not path.exists():
            continue
        text = " ".join(filter(None, [
            str(r.get("Category","")),
            str(r.get("Short_Description","")),
            str(r.get("Main_Color","")),
            str(r.get("Special_Features","")),
        ]))
        items.append({
            "id": r["Item_ID"],
            "category": str(r.get("Category","")),
            "desc": str(r.get("Short_Description","")),
            "color": str(r.get("Main_Color","")),
            "features": str(r.get("Special_Features","")),
            "photo": photo,
            "b64": to_b64(path),
            "img_emb": encode_image(path),
            "txt_emb": encode_text(text),
        })
    print(f"Loaded {len(items)} items")
    return items

CATALOGUE = load_catalogue()

@app.route("/", methods=["GET","POST"])
def index():
    results = []
    no_match = False
    if request.method == "POST":
        f = request.files.get("photo")
        q_cat = request.form.get("category","").strip()
        q_desc = request.form.get("description","").strip()
        q_color = request.form.get("color","").strip()
        q_feat = request.form.get("features","").strip()
        q_text = " ".join(filter(None, [q_cat, q_desc, q_color, q_feat]))

        if f and f.filename:
            q_img = encode_image(f.read())
            q_txt = encode_text(q_text)
            scored = []
            for it in CATALOGUE:
                sim = (q_img @ it["img_emb"].T).item()
                if q_txt is not None and it["txt_emb"] is not None:
                    tsim = (q_txt @ it["txt_emb"].T).item()
                    sim = 0.75 * sim + 0.25 * tsim
                scored.append((sim, it))
            scored.sort(key=lambda x: x[0], reverse=True)
            top = scored[:3]
            if not top or top[0][0] < THRESHOLD:
                no_match = True
            else:
                results = top
    return render_template("index.html", results=results, no_match=no_match, count=len(CATALOGUE))

if __name__ == "__main__":
    app.run(debug=True, port=5000)
