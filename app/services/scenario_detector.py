import logging
import re
from app.utils.openai_client import client

# ───── Logger ─────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger("scenario-detector")

def detect_scenario(user_text: str) -> int:
    """
    Classify the user query into one of scenarios 1–7.
    Returns: int in {1,2,3,4,5,6,7} or -1 on error.
    """
    system = (
        "You are a strict scenario classifier for a Persian shopping assistant. "
        "Return ONLY one digit 1..7 with no extra text. "
        "If the query mentions both: "
        "- product attributes (capacity, color, brand, features) "
        "AND "
        "- seller filters (city, rating, warranty, etc.) "
        "then classify as Scenario 4 (clarification), NOT Scenario 3."
    )


    prompt = f"""
شما یک دسته‌بند سناریو برای دستیار خرید هستید. یکی از سناریوهای ۱ تا ۷ را بر اساس کوئری کاربر انتخاب کنید.

سناریوها:
1 → کاربر یک محصول مشخص را می‌خواهد/می‌بیند/می‌پرسد (باید base_random_key بدهیم).
2 → کاربر درباره «یک ویژگی مشخصِ یک محصول مشخص» سؤال دارد (باید message بدهیم).
3 → کاربر درباره «فروشنده‌ها/قیمت‌ها» برای «یک محصول مشخص» می‌پرسد (باید message بدهیم).
4 → درخواست کلی/مبهم است و باید شفاف‌سازی کنیم (در نهایت member_random_keys).
5 → مقایسه‌ی دو یا چند محصول و انتخاب بهتر (message + base_random_key).
6 → کاربر تصویری داده و می‌پرسد «شیء/مفهوم اصلی تصویر چیست؟» (message).
7 → کاربر تصویری داده و «یک محصول مرتبط با تصویر» می‌خواهد (base_random_key).

قواعد تصمیم‌گیریِ مهم:
- «۳ در برابر ۴»: اگر کاربر درباره قیمت/فروشنده‌ها حرف می‌زند «و محصول مشخص است» (کد/مدل/نام دقیق یا برند+مدل روشن) → ۳؛
  اگر درباره قیمت/فروشنده‌ها حرف می‌زند «ولی محصول مشخص نیست/مبهم است» → ۴.
- «۶ در برابر ۷»: اگر سؤال «شناسایی شیء/مفهوم تصویر» باشد → ۶؛ اگر «محصول مرتبط با تصویر» بخواهد → ۷.
- اگر کاربر صرفاً یک محصول مشخص را می‌خواهد/می‌بیند → ۱.
- اگر درباره ویژگی یک محصول مشخص بپرسد (مثلاً عرض/وزن/ظرفیت/سال ساخت) → ۲.
- اگر دو یا چند محصول را برای مقایسه ذکر کند → ۵.

فقط یک رقم از مجموعه {{1,2,3,4,5,6,7}} خروجی بده. هیچ متن اضافه‌ای ننویس.

مثال‌ها:
Query: "لطفاً دراور چهار کشو (کد D14) را برای من تهیه کنید." → 1
Query: "عرض پارچه تریکو جودون 1/30 لاکرا گردباف نوریس به رنگ زرد طلایی چقدره؟" → 2
Query: "کمترین قیمت برای گیاه طبیعی بلک گلد بنسای نارگل کد 0108 چقدره؟" → 3
Query: "یه میز تحریر برای اتاق کار می‌خوام." → 4
Query: "ماگ هندوانه کد 1375 بهتره یا ماگ لته کد 741؟" → 5
Query: "شیء و مفهوم اصلی در تصویر چیست؟" → 6
Query: "یک محصول مرتبط مناسب با تصویر به من بدهید." → 7

اکنون دسته‌بندی کن:
"{user_text}"
"""

    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            temperature=0,
            max_tokens=4,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        raw = resp.choices[0].message.content.strip()

        # پاک‌کردن fence احتمالی و استخراج اولین رقم معتبر 1..7
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:\w+)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()

        m = re.search(r"[1-7]", raw)
        digit = int(m.group(0)) if m else -1
        return digit
    except Exception as e:
        logger.error(f"detect_scenario failed: {e}")
        return -1
