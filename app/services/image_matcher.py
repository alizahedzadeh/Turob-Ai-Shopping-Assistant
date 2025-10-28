import base64, io
from PIL import Image
import imagehash
import pandas as pd
from tqdm import tqdm

# 🔹 دیتاست محصولات با phash
def get_products_with_phash():
    return pd.read_parquet("data/use/base_products_phash_only.parquet")

def phash_from_base64(b64_str: str):
    image_data = base64.b64decode(b64_str)
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    return str(imagehash.phash(image))

def find_best_match_from_image(user_b64: str, df: pd.DataFrame):
    user_phash = phash_from_base64(user_b64)

    best_key = None
    best_dist = 1e9

    for _, row in tqdm(df.iterrows(), total=len(df), desc="🔍 Searching"):
        dist = imagehash.hex_to_hash(user_phash) - imagehash.hex_to_hash(row["image_phash"])
        if dist < best_dist:
            best_dist = dist
            best_key = row["random_key"]

    return best_key, best_dist
