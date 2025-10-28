# app/services/clarification_manager.py
import json, re, logging
import pandas as pd
from app.utils.openai_client import client
from app.services.single_product_matcher import find_base_random_key, get_members_for_product
from app.services.intent_detector import detect_member_or_price_intent
from app.services.data_loader import get_products_df, get_members
logger = logging.getLogger("clarification")

def check_user_confirmation(user_text: str) -> str:
    """
    Use LLM to detect if user confirmed, rejected, or neutral.
    Returns one of: 'confirm', 'reject', 'neutral'
    """
    system_prompt = (
        "You are a Persian shopping assistant confirmation detector. "
        "Classify the user message strictly into one of these: "
        "- confirm (user accepted or liked the option, e.g. 'بله همین عالیه', 'درسته', 'اوکی') "
        "- reject (user declined, e.g. 'نه این مناسب نیست', 'خوب نیست') "
        "- neutral (anything else, e.g. asking for more info). "
        "Return ONLY one of these three words."
    )

    response = client.responses.create(
        model="gpt-4o",
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
    )

    label = response.output_text.strip().lower()
    if label not in ["confirm", "reject", "neutral"]:
        return "neutral"
    return label


def filter_sellers(sellers: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """
    Apply filters (city, warranty, score_min, score_max) to sellers DataFrame.
    Returns a filtered DataFrame.
    """
    if sellers.empty or not filters:
        return sellers

    df = sellers.copy()

    # فیلتر شهر
    if filters.get("city"):
        df = df[df["shop_city_name"].isin(filters["city"])]

    # فیلتر ضمانت
    if filters.get("warranty") is not None:
        df = df[df["shop_has_warranty"] == filters["warranty"]]

    # فیلتر حداقل امتیاز
    if filters.get("score_min") is not None:
        df = df[df["shop_score"] >= filters["score_min"]]

    # فیلتر حداکثر امتیاز
    if filters.get("score_max") is not None:
        df = df[df["shop_score"] <= filters["score_max"]]

    return df


class ClarifyState:
    def __init__(self, chat_id: str):
        self.chat_id = chat_id
        self.turn = 0
        self.user_history: list[str] = []

    def add_user(self, text: str):
        self.turn += 1
        if text:
            self.user_history.append(text.strip())
        logger.info(f"[{self.chat_id}] 📥 Turn {self.turn} | Added user text: {text}")


def _strip_md_fence(s: str) -> str:
    if s and s.startswith("```"):
        return re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    return s


def handle_scenario4_turn(chat_id: str, user_text: str, state_store: dict):
    """
    Manage a Scenario 4 (clarification needed).
    Up to 5 turns, collect context. If user confirms early → stop immediately.
    """

    # ─── تاریخچه چت ───
    history = state_store.get(chat_id, {"messages": [], "last_seller": None})
    history["messages"].append(user_text)
    state_store[chat_id] = history

    logger.info("💬 Scenario 4 | chat_id=%s | turn=%d | user_text='%s'",
                chat_id, len(history["messages"]), user_text)

    # ─── چک کنیم آیا کاربر تایید/رد کرده ───
    label = check_user_confirmation(user_text)

    if label == "confirm" and history.get("last_seller"):
        best_seller = history["last_seller"]
        logger.info("✅ Scenario 4 | chat_id=%s | user confirmed seller=%s",
                    chat_id, best_seller)
        return {
            "done": True,
            "message": "فروشنده مورد نظر تایید شد ✅",
            "member_random_keys": [best_seller],
        }

    if label == "reject":
        logger.info("❌ Scenario 4 | chat_id=%s | user rejected last option",
                    chat_id)
        # ادامه می‌دیم ولی به سقف ۵ دقت می‌کنیم

    # ─── اگر هنوز کمتر از 5 پیام داریم ───
    if len(history["messages"]) < 5:
        return {
            "done": False,
            "message": "ممنون، لطفاً کمی بیشتر توضیح بدهید تا دقیق‌تر کمکتون کنم."
        }

    # ─── حالا باید نتیجه نهایی بدیم ───
    full_query = " ".join(history["messages"])
    logger.info("🔎 Scenario 4 | chat_id=%s | full_query='%s'", chat_id, full_query)

    base_df = get_products_df()
    members_df = get_members()

    # ─── پیدا کردن محصول پایه ───
    base_key = find_base_random_key(full_query)
    if not base_key:
        logger.warning("⚠️ Scenario 4 | chat_id=%s | no product found after clarification",
                       chat_id)
        return {"done": True, "message": "محصولی با این مشخصات پیدا نشد.", "member_random_keys": []}

    # ─── گرفتن فروشنده‌ها ───
    sellers = get_members_for_product(base_df, members_df, base_key)

    # ─── گرفتن intent + فیلتر ───
    intent = detect_member_or_price_intent(full_query)
    filters = intent.get("filters", {})

    sellers = filter_sellers(sellers, filters)

    if sellers.empty:
        logger.warning("⚠️ Scenario 4 | chat_id=%s | no sellers after filters",
                       chat_id)
        return {"done": True, "message": "هیچ فروشنده‌ای با این شرایط پیدا نشد.", "member_random_keys": []}

    # ─── انتخاب بهترین فروشنده ───
    best_seller = (
        sellers.sort_values(by=["shop_score", "price"], ascending=[False, True])
        .iloc[0]["random_key"]
    )

    history["last_seller"] = best_seller
    state_store[chat_id] = history

    logger.info("✅ Scenario 4 | chat_id=%s | best_seller=%s",
                chat_id, best_seller)

    return {
        "done": True,
        "message": "این فروشنده مناسب‌ترین گزینه برای شماست.",
        "member_random_keys": [best_seller],
    }




