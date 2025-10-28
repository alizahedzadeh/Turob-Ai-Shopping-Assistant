import logging
from app.utils.openai_client import client
import json, re

# ───── Logger ─────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger("intent-detector")

def detect_member_or_price_intent(user_text: str) -> dict:
    """
    Detect user's query intent about sellers/prices with filters.
    Returns a structured dict:
    {
      "metric": "min"|"max"|"avg"|"count"|"price",
      "filters": {
        "city": [list of city names] or null,
        "warranty": true/false or null,
        "score_min": number or null,
        "score_max": number or null
      }
    }
    """
    prompt = f"""
    You are a classifier for product seller/price queries.

    The User Query : "{user_text}"

    Your task:
    - Extract what the user wants to calculate:
      * min → minimum price
      * max → maximum price
      * avg → average price
      * count → number of sellers
      * price → just return prices
    - Also extract optional filters:
      * city: if user mentions city names (e.g. تهران, اصفهان).
      * warranty: if user says with warranty (true) or without warranty (false).
      * score_min / score_max: numeric range if user mentions rating like "بین 3 و 5".

    Output JSON only in this schema:
    {{
      "metric": "min"|"max"|"avg"|"count"|"price",
      "filters": {{
        "city": [list of strings or null],
        "warranty": true|false|null,
        "score_min": number or null,
        "score_max": number or null
      }}
    }}
    """

    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.choices[0].message.content.strip()

        # 🧹 پاک کردن بلاک‌های مارک‌داون
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE|re.DOTALL).strip()
        logger.info(f"Returned json : {raw}")
        return json.loads(raw)

    except Exception as e:
        logger.error(f"❌ Failed to detect intent: {e}")
        return {
            "metric": "min",
            "filters": {"city": None, "warranty": None, "score_min": None, "score_max": None}
        }

