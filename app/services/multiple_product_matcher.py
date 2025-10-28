import json
import logging
import re
from app.services.data_loader import get_products_df
from app.services.single_product_matcher import hybrid_search, rerank_with_embeddings, refine_query_llm
from app.utils.openai_client import client

# ───── Logger ─────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger("multiple-product-matcher")

# ───── LLM Parsing ─────
def preprocess_multiple_query_llm(raw_query: str) -> dict:
    """
    Scenario 5 parser → always extract multiple items + comparison criteria.
    Output schema:
    {
      "items": [ {...}, {...} ],
      "criteria": "..."
    }
    """
    logger.info(f"🔎 Sending query to LLM for parsing (multi only): {raw_query}")

    system_prompt = """
    You are a comparative product query parser for a shopping assistant.
    The user may mention two or more base products and a comparison criterion.
    Output valid JSON only (no explanations).
    Use english digits in codes.

    Schema:
    {
      "items": [
        {
          "category": string or null,
          "code": string or null,
          "brand": string or null,
          "keywords": string[],
          "match_text": string
        }
      ],
      "criteria": string or null
    }
    Rules:
    - Extract every distinct product mention into an item.
    - If a code/SKU appears (e.g., 1375, 741), put it in "code" with english digits.
    - Keep keywords minimal but informative (e.g., 'کارتونی', 'فانتزی').
    - Do NOT include explanations outside the JSON.
    """

    few_shot_examples = [
        {
            "input": "کدام یک از این ماگ‌های خرید ماگ-لیوان هندوانه فانتزی و کارتونی کد 1375 یا ماگ لته خوری سرامیکی با زیره کد 741 دارای سبک کارتونی و فانتزی بوده و برای کودکان یا نوجوانان مناسب‌تر است؟",
            "output": {
                "items": [
                    {
                        "category": "ماگ",
                        "code": "1375",
                        "brand": None,
                        "keywords": ["هندوانه", "کارتونی", "فانتزی"],
                        "match_text": "ماگ لیوان هندوانه فانتزی کارتونی کد 1375"
                    },
                    {
                        "category": "ماگ",
                        "code": "741",
                        "brand": None,
                        "keywords": ["لته", "سرامیکی", "زیره"],
                        "match_text": "ماگ لته خوری سرامیکی با زیره کد 741"
                    }
                ],
                "criteria": "سبک کارتونی و فانتزی مناسب برای کودکان/نوجوانان"
            }
        }
    ]

    messages = [{"role": "system", "content": system_prompt}]
    for ex in few_shot_examples:
        messages.append({"role": "user", "content": ex["input"]})
        messages.append({"role": "assistant", "content": json.dumps(ex["output"], ensure_ascii=False)})

    messages.append({"role": "user", "content": raw_query})

    resp = client.chat.completions.create(model="gpt-4o", messages=messages)

    try:
        content = resp.choices[0].message.content.strip()
        if content.startswith("```"):
            # remove ```json fences if present
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE|re.DOTALL).strip()

        parsed = json.loads(content)

        # normalize structure
        items = parsed.get("items", []) or []
        norm_items = []
        for it in items:
            norm_items.append({
                "category": it.get("category"),
                "code": it.get("code"),
                "brand": it.get("brand"),
                "keywords": it.get("keywords", []) or [],
                "match_text": it.get("match_text")
            })

        result = {
            "items": norm_items,
            "criteria": parsed.get("criteria")
        }
        logger.info(f"✅ LLM parsed (multi only): {result}")
        return result

    except Exception as e:
        logger.error(f"❌ Failed to parse LLM output (multi): {e}")
        return {"items": [], "criteria": None}

def find_multiple_base_keys(user_text: str, max_products: int = 5) -> dict:
    """
    Scenario 5: find multiple base_random_keys mentioned in user query.
    Returns dict:
    {
      "keys": ["abc123", "def456"],
      "criteria": "متن معیار مقایسه"
    }
    """
    try:
        logger.info(f"=== Processing multi-product query ===\n{user_text}")
        
        # ۱. پارس اولیه
        parsed = preprocess_multiple_query_llm(user_text)
        items = parsed.get("items", [])
        criteria = parsed.get("criteria")

        if not items:
            logger.warning("⚠️ No items extracted from query")
            return {"keys": [], "criteria": criteria}

        df = get_products_df()
        found_keys = []

        # ۲. برای هر آیتم → سرچ در دیتابیس
        for it in items:
            candidates = hybrid_search(df, it, limit=max_products)

            # اگر نتیجه خالی بود → refine
            if candidates.empty:
                refined = refine_query_llm(user_text, {"items": [it], "criteria": criteria})
                candidates = hybrid_search(df, refined.get("items", [{}])[0], limit=max_products)

            # اگر هنوز خالیه → برو سراغ بعدی
            if candidates.empty:
                logger.warning(f"⚠️ No match found for item={it}")
                continue

            # ۳. ریرنک و انتخاب بهترین
            reranked = rerank_with_embeddings(user_text, candidates)
            best_key = reranked.iloc[0]["random_key"]
            found_keys.append(best_key)
            logger.info(f"✅ Found base_random_key={best_key} for item={it}")

        return {"keys": found_keys, "criteria": criteria}

    except Exception as e:
        logger.exception(f"find_multiple_base_keys failed: {e}")
        return {"keys": [], "criteria": None}


def answer_comparison_query(user_text: str, keys: list[str], criteria: str = None) -> dict:
    """
    Scenario 5: given multiple base_random_keys, decide which is better for the user's need.
    Returns dict:
    {
      "key": "best_random_key",
      "message": "reasoning text for user"
    }
    """
    try:
        if not keys:
            logger.warning("⚠️ No candidate keys provided for comparison")
            return {"key": None, "message": "هیچ محصولی یافت نشد."}

        df = get_products_df()
        products = []
        for k in keys:
            row = df[df["random_key"] == k]
            if not row.empty:
                prod = row.iloc[0].to_dict()
                products.append({"random_key": k, "name": prod.get("persian_name"), "features": prod.get("extra_features", {})})

        if not products:
            logger.warning("⚠️ No product data found for given keys")
            return {"key": None, "message": "اطلاعات محصولات موجود نیست."}

        # آماده‌سازی پرامپت برای LLM
        prompt = {
            "instruction": f"""
            The user asked: "{user_text}"
            Comparison criteria: "{criteria or 'not specified'}"

            You are given multiple products with details. 
            Decide which product is best for the user's criteria and explain why.
            Output valid JSON only:
            {{
              "best_key": "...",   // must be one of the random_keys
              "reason": "short explanation in Persian"
            }}
            """,
            "products": products
        }

        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": json.dumps(prompt, ensure_ascii=False)}],
        )

        content = resp.choices[0].message.content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE|re.DOTALL).strip()

        parsed = json.loads(content)

        result = {
            "key": parsed.get("best_key"),
            "message": parsed.get("reason")
        }
        logger.info(f"✅ Comparison result: {result}")
        return result

    except Exception as e:
        logger.exception(f"answer_comparison_query failed: {e}")
        return {"key": None, "message": "خطا در مقایسه محصولات"}
