import logging
from app.utils.openai_client import client

# ───── Logger ─────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
)
logger = logging.getLogger("task6-image-product-data")

def answer_image_with_data(image_base64: str, product_data: str) -> str:
    """
    Scenario 6 (image + product data):
    1. Model sees the image and the given product information.
    2. Must return only a short Persian phrase that best matches the product.
    """
    try:
        response = client.responses.create(
            model="gpt-4o-mini",  # سبک و سریع
            input=[{
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": f"""
                        کاربر یک تصویر فرستاده است. 
                        در کنار آن اطلاعات محصول در اختیار شماست:

                        {product_data}

                        وظیفه شما:
                        1. با توجه به تصویر و اطلاعات بالا، محصول اصلی را تشخیص بده.
                        2. خروجی باید فقط یک عبارت کوتاه فارسی باشد 
                           (مثال: 'پتو', 'کیف', 'گوشی سامسونگ').
                        3. هیچ توضیح اضافه‌ای ننویس.
                        """
                    },
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{image_base64}",
                        "detail": "high"
                    }
                ],
            }],
        )
        return response.output_text.strip()

    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return ""
