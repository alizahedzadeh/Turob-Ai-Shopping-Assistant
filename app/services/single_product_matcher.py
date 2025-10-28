import json
import logging
import numpy as np
import pandas as pd
from app.services.data_loader import get_products_df
from app.services.intent_detector import detect_member_or_price_intent
from sklearn.metrics.pairwise import cosine_similarity
from app.services.data_loader import get_products_df
from app.utils.openai_client import client
import re
import joblib



# ───── Logger ─────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger("product-matcher")

def normalize_text(text: str) -> str:
    if not text: 
        return ""
    text = text.replace("ي", "ی").replace("ك", "ک")
    persian_digits = "۰۱۲۳۴۵۶۷۸۹"
    english_digits = "0123456789"
    trans_table = str.maketrans(persian_digits, english_digits)
    text = text.translate(trans_table)
    text = re.sub(r"[\u200c\u200f]", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ───── LLM Parsing ─────
def preprocess_query_llm(raw_query: str) -> dict:
    logger.info(f"🔎 Sending query to LLM for parsing: {raw_query}")
    system_prompt = """
    You are a product query parser for a shopping assistant.
    Just use english number in your results.
    Only return valid JSON (no explanations).
    Keys:
      category: string or null
      code: string or null
      brand: string or null
      keywords: list of strings
      match_text: short phrase aligned with persian_name in DB
    """

    few_shot_examples = [
        {
            "input": "لطفاً فرش اُپال فیروزه ای 700 شانه را برایم پیدا کنید.",
            "output": {
                "category": "فرش",
                "code": None,
                "brand": "اُپال",
                "keywords": ["فیروزه ای", "700 شانه"],
                "match_text": "فرش 700شانه اُپال فیروزه ای"
            }
        },
        {
            "input": "من دنبال صندلی تاب مدل chioco هستم.",
            "output": {
                "category": "صندلی تاب",
                "code": None,
                "brand": None,
                "keywords": ["مدل chioco"],
                "match_text": "صندلی تاب مدل chioco"
            }
        }
    ]

    messages = [{"role": "system", "content": system_prompt}]
    for ex in few_shot_examples:
        messages.append({"role": "user", "content": ex["input"]})
        messages.append({"role": "assistant", "content": json.dumps(ex["output"], ensure_ascii=False)})

    messages.append({"role": "user", "content": raw_query})

    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
    )
    try:
        parsed = json.loads(resp.choices[0].message.content)
        logger.info(f"✅ LLM parsed output: {parsed}")
        return parsed
    except Exception as e:
        logger.error(f"❌ Failed to parse LLM output: {e}")
        return {"category": None, "code": None, "brand": None, "keywords": [], "match_text": None}

# ───── Hybrid Search (pandas) ─────
_tfidf, _tfidf_matrix = joblib.load("data/use/tfidf.pkl")


def hybrid_search(df: pd.DataFrame, qinfo: dict, limit=5):
    """
    Simple hybrid search:
    1. Use TF-IDF similarity to find candidate products.
    2. Re-rank candidates with embeddings.
    """

    # --- 1. Build query text from qinfo ---
    query_text = " ".join(filter(None, [
        qinfo.get("category"),
        qinfo.get("brand"),
        qinfo.get("match_text"),
        qinfo.get("code"),
    ]))

    if not query_text.strip():
        return pd.DataFrame()  # no query → nothing to search

    # --- 2. TF-IDF retrieval ---
    q_vec = _tfidf.transform([query_text])
    sims = cosine_similarity(q_vec, _tfidf_matrix).flatten()
    top_idx = sims.argsort()[::-1][:limit * 10]   # grab more for rerank
    candidates = df.iloc[top_idx].copy()
    candidates["tfidf_score"] = sims[top_idx]

    if candidates.empty:
        return candidates

    # --- 3. Embedding re-rank ---
    reranked = rerank_with_embeddings(query_text, candidates)

    # --- 4. Return top-N ---
    return reranked.head(limit)

# ───── Hybrid Search (pandas) ─────
def hybrid_search_pre(df: pd.DataFrame, qinfo: dict, limit=5):
    logger.info(f"🔎 Starting hybrid search with qinfo={qinfo}")
    results = pd.DataFrame()

    # 1. Exact code + AND category/keywords
    if qinfo.get("code"):
        logger.debug(f"Step 1: searching by code={qinfo['code']}")
        expr = df["name_norm"].str.contains(normalize_text(qinfo["code"]), case=False, na=False)
        if qinfo.get("category"):
            expr &= df["name_norm"].str.contains(normalize_text(qinfo["category"]), case=False, na=False)
        for kw in qinfo.get("keywords", []):
            expr &= df["name_norm"].str.contains(normalize_text(kw), case=False, na=False)
        results = df[expr]
        logger.info(f"Step 1 → {len(results)} matches")

    # 2. Category + relaxed keyword matching
    if results.empty and qinfo.get("category"):
        logger.debug(f"Step 2: searching by category={qinfo['category']} with relaxed keywords")
        expr = df["name_norm"].str.contains(normalize_text(qinfo["category"]), case=False, na=False)
        kws = [normalize_text(k) for k in qinfo.get("keywords", []) if k]
        if kws:
            kw_exprs = [df["name_norm"].str.contains(k, case=False, na=False) for k in kws]
            kw_sum = sum(kw_exprs)
            expr &= kw_sum >= (len(kw_exprs) // 2 + 1)
        results = df[expr]
        logger.info(f"Step 2 → {len(results)} matches")

    # 3. match_text fallback
    if results.empty and qinfo.get("match_text"):
        logger.debug(f"Step 3: searching by match_text={qinfo['match_text']}")
        expr = df["name_norm"].str.contains(normalize_text(qinfo["match_text"]), case=False, na=False)
        results = df[expr]
        logger.info(f"Step 3 → {len(results)} matches")

    # 4. Raw persian_name fallback
    if results.empty:
        logger.warning("No match found in normalized column, trying raw persian_name")
        if qinfo.get("code"):
            expr = df["persian_name"].str.contains(qinfo["code"], case=False, na=False)
            results = df[expr]
        if results.empty and qinfo.get("match_text"):
            expr = df["persian_name"].str.contains(qinfo["match_text"], case=False, na=False)
            expr = df["search_text"].str.contains(qinfo["match_text"], case=False, na=False)
            results = df[expr]
        logger.info(f"Step 4 (raw fallback) → {len(results)} matches")

    if results.empty:
        logger.error("❌ hybrid_search → No candidates found at all")
    else:
        logger.info(f"✅ hybrid_search → returning top {min(limit, len(results))} results")

    return results.head(limit)



# ───── Embeddings ─────
def embed_batch(texts: list[str]) -> list[np.ndarray]:
    logger.info(f"Embedding {len(texts)} texts...")
    resp = client.embeddings.create(
        model="text-embedding-3-large",
        input=texts
    )
    if hasattr(resp, "data"):
        embs = [np.array(d.embedding) for d in resp.data]
    elif isinstance(resp, dict) and "data" in resp:
        embs = [np.array(d["embedding"]) for d in resp["data"]]
    else:
        obj = json.loads(str(resp))
        embs = [np.array(d["embedding"]) for d in obj["data"]]
    logger.info("✅ Embeddings generated successfully")
    return embs

# ───── Reranking ─────
def rerank_with_embeddings(query: str, candidates: pd.DataFrame) -> pd.DataFrame:
    logger.info(f"🔎 Reranking {len(candidates)} candidates with embeddings")
    if candidates.empty:
        logger.warning("⚠️ No candidates to rerank")
        return candidates

    texts = [query] + candidates["persian_name"].tolist()
    embs = embed_batch(texts)
    q_emb, cand_embs = embs[0], embs[1:]

    sims = [float(np.dot(q_emb, e) / (np.linalg.norm(q_emb) * np.linalg.norm(e))) for e in cand_embs]

    candidates = candidates.copy()
    candidates["similarity"] = sims
    candidates = candidates.sort_values("similarity", ascending=False)
    logger.info("✅ Reranking complete")
    return candidates

import joblib

# tfidf و ماتریس از قبل باید ساخته و ذخیره شده باشه
_tfidf, _tfidf_matrix = joblib.load("data/use/tfidf.pkl")
def hybrid_search(df: pd.DataFrame, qinfo: dict, limit=5):
    """
    Simple hybrid search:
    1. Use TF-IDF similarity to find candidate products.
    2. Re-rank candidates with embeddings.
    """

    # --- 1. Build query text from qinfo ---
    query_text = " ".join(filter(None, [
        qinfo.get("category"),
        qinfo.get("brand"),
        " ".join(qinfo.get("keywords", [])),
        qinfo.get("match_text"),
        qinfo.get("code"),
    ]))

    if not query_text.strip():
        return pd.DataFrame()  # no query → nothing to search

    # --- 2. TF-IDF retrieval ---
    q_vec = _tfidf.transform([query_text])
    sims = cosine_similarity(q_vec, _tfidf_matrix).flatten()
    top_idx = sims.argsort()[::-1][:limit * 10]   # grab more for rerank
    candidates = df.iloc[top_idx].copy()
    candidates["tfidf_score"] = sims[top_idx]

    if candidates.empty:
        return candidates

    # --- 3. Embedding re-rank ---
    reranked = rerank_with_embeddings(query_text, candidates)

    # --- 4. Return top-N ---
    return reranked.head(limit)


def refine_query_llm(raw_query: str, prev_output: dict) -> dict:
    logger.warning("🔄 Refining query with LLM due to no matches")
    prompt = f"""
    The following product query was parsed incorrectly and returned no database matches.

    Original query: "{raw_query}"
    Previous parse: {json.dumps(prev_output, ensure_ascii=False)}

    Task:
    - Simplify category (keep only the main product type, remove adjectives like هدیه هنری).
    - Simplify brand (keep only if it is an actual brand, else null).
    - Keep code if it looks like a SKU (e.g., G0231).
    - Keep only essential keywords.
    - Return clean JSON with keys: category, code, brand, keywords, match_text.
    - Do not include explanations.
    """
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
    )
    try:
        refined = json.loads(resp.choices[0].message.content)
        logger.info(f"✅ Refined query: {refined}")
        return refined
    except Exception as e:
        logger.error(f"❌ Failed to refine query: {e}")
        return prev_output

# ───── Main API ─────
def find_base_random_key(user_text: str) -> str:
    try:
        logger.info(f"=== Processing new query ===\n{user_text}")
        qinfo = preprocess_query_llm(user_text)

        # Load dataset only once (cached)
        df = get_products_df()

        candidates = hybrid_search(df, qinfo, limit=10)

        # Try refinement if empty
        if candidates.empty:
            qinfo_refined = refine_query_llm(user_text, qinfo)
            candidates = hybrid_search(df, qinfo_refined, limit=10)

        if not candidates.empty:
            reranked = rerank_with_embeddings(user_text, candidates)
            best = reranked.iloc[0]["random_key"]
            logger.info(f"✅ Final selected base_random_key: {best}")
            return best
        else:
            logger.error("⚠️ No match found after all steps (even after refinement)")
            return ""

    except Exception as e:
        logger.exception(f"find_base_random_key failed: {e}")
        return ""

def answer_product_attribute(user_text: str) -> str:
    """
    Scenario 2: Extract an attribute of a specific product and return as message.
    """
    try:
        # 1. Find exact product (reuse Scenario 1 logic)
        base_key = find_base_random_key(user_text)
        if not base_key:
            logger.error("❌ No product found for attribute query")
            return ""

        df = get_products_df()
        product = df[df["random_key"] == base_key].iloc[0].to_dict()

        # 2. Ask LLM to extract the requested attribute from product features
        prompt = f"""
        The user asked the following question:
        "{user_text}"

        The product features are given as JSON:
        {product.get("extra_features", product)}

        Your task:
        - Identify which attribute the user is asking about (e.g., width, weight, capacity, size).
        - Look for its value in the product features.
        - If the exact value exists, return it.
        - If not, return the closest relevant value.
        - Output only the value in plain text (e.g., "1.18 متر").

        For example if ask about نو ، دست دو ، وضعیت محصول از نظر نو یا دسته دو You can check stock_status field.
        At then end answer in persian.
        """

        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
        )

        answer = resp.choices[0].message.content.strip()
        logger.info(f"🎯 Attribute answer: {answer}")
        return answer

    except Exception as e:
        logger.exception(f"answer_product_attribute failed: {e}")
        return ""

def get_product_by_key(base_key: str):
    df = get_products_df()
    row = df.loc[df["random_key"] == base_key]
    if row.empty:
        return None
    return row.iloc[0].to_dict()

def get_members_for_product(base_df: pd.DataFrame, members_df: pd.DataFrame, base_key: str) -> pd.DataFrame:
    """Return all member rows (shops) for a given base product."""
    product = base_df.loc[base_df["random_key"] == base_key]
    if product.empty:
        return pd.DataFrame()
    
    member_keys = product.iloc[0]["members"]
   
     # هندل حالت‌های مختلف
    if member_keys is None:
        return pd.DataFrame()
    if isinstance(member_keys, str) and member_keys.strip() == "":
        return pd.DataFrame()
    if isinstance(member_keys, (list, tuple)) and len(member_keys) == 0:
        return pd.DataFrame()
    if isinstance(member_keys, np.ndarray) and member_keys.size == 0:
        return pd.DataFrame()

    # حالا سرچ روی دیتاست فروشنده‌ها
    return members_df[members_df["base_random_key"] == base_key]

def answer_member_query(user_text: str, base_df: pd.DataFrame, members_df: pd.DataFrame, base_key: str) -> str:
    sellers = get_members_for_product(base_df, members_df, base_key)

    intent = detect_member_or_price_intent(user_text)
    metric = intent.get("metric", "min")
    filters = intent.get("filters", {})

    # ─── Apply filters ───
    if filters:
        # فیلتر شهر
        if filters.get("city"):
            sellers = sellers[sellers["shop_city_name"].isin(filters["city"])]

        # فیلتر ضمانت
        if filters.get("warranty") is not None:
            sellers = sellers[sellers["shop_has_warranty"] == filters["warranty"]]

        # فیلتر حداقل امتیاز
        if filters.get("score_min") is not None:
            sellers = sellers[sellers["shop_score"] >= filters["score_min"]]

        # فیلتر حداکثر امتیاز
        if filters.get("score_max") is not None:
            sellers = sellers[sellers["shop_score"] <= filters["score_max"]]

    # ─── Decide output ───
    if sellers.empty:
        return "0"
    elif metric == "seller_key":
        return sellers['random_key']
    elif metric == "product_key":
        return sellers['base_random_key']
    if metric == "min":
        return str(sellers["price"].min())
    elif metric == "max":
        return str(sellers["price"].max())
    elif metric == "avg":
        return str(round(sellers["price"].mean(), 2))
    elif metric == "count":
        return str(len(sellers))
    elif metric == "price":
        # برگردوندن همه قیمت‌ها (مثلاً به صورت لیست)
        return sellers["price"]
    else:
        return "0"

