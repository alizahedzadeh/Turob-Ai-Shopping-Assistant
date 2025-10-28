import logging
from fastapi import APIRouter
from app.schemas import ChatRequest, ChatResponse
from app.services.data_loader import get_products_df, get_members
from app.services.single_product_matcher import (
    find_base_random_key,
    answer_product_attribute,
    answer_member_query,
)
from app.services.scenario_detector import detect_scenario
from app.services.multiple_product_matcher import (
    find_multiple_base_keys,
    answer_comparison_query,
)
from app.services.object_detection import answer_image_with_data
from app.services.image_matcher import (
    get_products_with_phash, 
    find_best_match_from_image
)
from app.services.clarification_manager import ClarifyState, handle_scenario4_turn

logger = logging.getLogger(__name__)
router = APIRouter()

_convo_states: dict[str, ClarifyState] = {}


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest) -> ChatResponse:
    if not req.messages:
        logger.warning("❌ Empty request | chat_id=%s | messages=%s", req.chat_id, req.messages)
        return ChatResponse(message="empty request")

    # لاگ کامل ورودی
    logger.info("📩 New request | chat_id=%s | messages=%s", req.chat_id, req.messages)

    # متن پیام (اولین text)
    text = next((m.content for m in req.messages if m.type == "text"), "").strip()
    logger.debug("📝 Extracted text='%s' | chat_id=%s", text, req.chat_id)

    # 🏓 sanity checks
    if text.lower() == "ping":
        logger.debug("Ping request detected | chat_id=%s", req.chat_id)
        return ChatResponse(message="pong")

    if text.lower().startswith("return base random key"):
        key = text.split(":")[-1].strip()
        logger.debug("Returning base_random_key=%s | chat_id=%s", key, req.chat_id)
        return ChatResponse(base_random_keys=[key])

    if text.lower().startswith("return member random key"):
        key = text.split(":")[-1].strip()
        logger.debug("Returning member_random_key=%s | chat_id=%s", key, req.chat_id)
        return ChatResponse(member_random_keys=[key])

    # 🧭 detect scenario
    scenario = detect_scenario(text)
    logger.info("🔍 Detected scenario=%s | chat_id=%s", scenario, req.chat_id)

    # === Scenario 1: product search ===
    if scenario == 1:
        base_key = find_base_random_key(text)
        if base_key:
            logger.info("✅ Scenario 1 | chat_id=%s | base_random_key=%s", req.chat_id, base_key)
            return ChatResponse(base_random_keys=[base_key])
        else:
            logger.warning("⚠️ Scenario 1 | chat_id=%s | no product found | query='%s'", req.chat_id, text)
            return ChatResponse(base_random_keys=["random"])

    # === Scenario 2: product attribute ===
    elif scenario == 2:
        msg = answer_product_attribute(text)
        if msg:
            logger.info("✅ Scenario 2 | chat_id=%s | message='%s'", req.chat_id, msg)
            return ChatResponse(message=msg)
        else:
            logger.warning("⚠️ Scenario 2 | chat_id=%s | no attribute extracted | query='%s'", req.chat_id, text)
            return ChatResponse(message="موفق به پیدا کردن اطلاعات نشدیم")

    # === Scenario 3: sellers/prices ===
    elif scenario == 3:
        base_df = get_products_df()
        members_df = get_members()
        base_key = find_base_random_key(text)
        logger.debug("Scenario 3 | chat_id=%s | base_key=%s", req.chat_id, base_key)
        if base_key:
            message = answer_member_query(text, base_df, members_df, base_key)
            logger.info("✅ Scenario 3 | chat_id=%s | base_key=%s | message=%s", req.chat_id, base_key, message)
            return ChatResponse(message=message)
        else:
            logger.warning("⚠️ Scenario 3 | chat_id=%s | no product found | query='%s'", req.chat_id, text)
            return ChatResponse(message="محصولی با این اطلاعات پیدا نشد")
        
    # === Scenario 4: clarification dialog ===
    elif scenario == 4:
        text_msg = next((m.content for m in req.messages if m.type == "text"), "")

        
        result = handle_scenario4_turn(
            chat_id=req.chat_id,
            user_text=text_msg,
            state_store=_convo_states,
        )

        if result["done"]:
            # ✅ حالت تأیید زودتر یا پایان در نوبت پنجم
            logger.info(
                "✅ Scenario 4 | chat_id=%s | finished | message=%s | keys=%s",
                req.chat_id,
                result.get("message"),
                result.get("member_random_keys"),
            )
            return ChatResponse(
                member_random_keys=[result.get("member_random_keys")]
            )
        else:
            # 🔄 هنوز نیاز به تعامل بیشتر
            logger.info(
                "🔄 Scenario 4 | chat_id=%s | asking more info | message=%s",
                req.chat_id,
                result.get("message"),
            )
            return ChatResponse(member_random_keys=['random'])



    # === Scenario 5: product comparison ===
    elif scenario == 5:
        multi = find_multiple_base_keys(text)
        keys, criteria = multi.get("keys", []), multi.get("criteria")
        logger.debug("Scenario 5 | chat_id=%s | keys=%s | criteria=%s", req.chat_id, keys, criteria)

        if not keys or len(keys) < 2:
            logger.warning("⚠️ Scenario 5 | chat_id=%s | less than 2 products found | query='%s'", req.chat_id, text)
            return ChatResponse(message="محصولات کافی برای مقایسه یافت نشد.")

        result = answer_comparison_query(text, keys, criteria)
        best_key, reason = result.get("key"), result.get("message")
        logger.info("Scenario 5 | chat_id=%s | result=%s", req.chat_id, result)

        if best_key:
            logger.info("✅ Scenario 5 | chat_id=%s | best_key=%s | reason=%s", req.chat_id, best_key, reason)
            return ChatResponse(message=reason, base_random_keys=[best_key])
        else:
            logger.error("❌ Scenario 5 | chat_id=%s | comparison failed | query='%s'", req.chat_id, text)
            return ChatResponse(message="خطا در مقایسه محصولات")

    # === Scenario 6: main object in image ===
    elif scenario == 6:
        text_msg = next((m.content for m in req.messages if m.type == "text"), "")
        image_msg = next((m.content for m in req.messages if m.type == "image"), "")

        logger.debug(
            "📥 Scenario 6 | chat_id=%s | text_msg='%s' | image_len=%s",
            req.chat_id,
            text_msg,
            len(image_msg) if image_msg else 0
        )

        if not image_msg:
            logger.warning("⚠️ Scenario 6 | no image found | chat_id=%s", req.chat_id)
            return ChatResponse(message="محصولی پیدا نشد")

        try:
            # پاک‌سازی base64
            image_b64 = image_msg.replace("data:image/jpeg;base64,", "")

            # ---- مرحله ۱: لود دیتاست ----
            df = get_products_with_phash()
            logger.debug("📦 Scenario 6 | loaded dataset with %s products", len(df))

            # ---- مرحله ۲: پیدا کردن نزدیک‌ترین محصول ----
            best_key, best_dist = find_best_match_from_image(image_b64, df)
            logger.debug(
                "🔑 Scenario 6 | best_key=%s | best_dist=%s",
                best_key, best_dist
            )

            if best_key is None:
                logger.warning("⚠️ Scenario 6 | no match found | chat_id=%s", req.chat_id)
                return ChatResponse(message="محصول مشابهی پیدا نشد.")

            # ---- مرحله ۳: گرفتن اطلاعات محصول ----
            product_row = df.loc[df["random_key"] == best_key].iloc[0]
            product_data = f"""
            نام محصول: {product_row.get('name_norm', '')}
            """
            logger.debug("📝 Scenario 6 | product_data=%s", product_data.strip())

            # ---- مرحله ۴: صدا زدن مدل با عکس + دیتای محصول ----
            answer = answer_image_with_data(image_b64, product_data)

            # ---- مرحله ۵: لاگ نهایی ----
            logger.info(
                "✅ Scenario 6 | chat_id=%s | answer='%s' | best_key=%s | best_dist=%s",
                req.chat_id, answer, best_key, best_dist
            )

            return ChatResponse(message=answer)

        except Exception as e:
            logger.exception("❌ Scenario 6 | chat_id=%s | error=%s", req.chat_id, e)
            return ChatResponse(message="Error while processing image query.")

    # === Scenario 7: map image to base product ===
    elif scenario == 7:
        text_msg = next((m.content for m in req.messages if m.type == "text"), "")
        image_msg = next((m.content for m in req.messages if m.type == "image"), "")

        logger.debug(
            "📥 Scenario 7 | chat_id=%s | text_msg='%s' | image_len=%s",
            req.chat_id,
            text_msg,
            len(image_msg) if image_msg else 0
        )

        if not image_msg:
            logger.warning("⚠️ Scenario 7 | no image found | chat_id=%s", req.chat_id)
            return ChatResponse(base_random_keys=["random"])

        try:
            # ---- مرحله ۱: پاک‌سازی base64 ----
            image_b64 = image_msg.replace("data:image/jpeg;base64,", "")

            # ---- مرحله ۲: لود دیتاست با phash ----
            df = get_products_with_phash()
            logger.debug("📦 Scenario 7 | loaded dataset with %s products", len(df))

            # ---- مرحله ۳: پیدا کردن نزدیک‌ترین محصول ----
            best_key, best_dist = find_best_match_from_image(image_b64, df)
            logger.debug(
                "🔑 Scenario 7 | best_key=%s | best_dist=%s",
                best_key, best_dist
            )

            if best_key is None:
                logger.warning("⚠️ Scenario 7 | no match found | chat_id=%s", req.chat_id)
                return ChatResponse(base_random_keys=["random"])

            # ---- مرحله ۴: گرفتن اطلاعات محصول ----
            product_row = df.loc[df["random_key"] == best_key].iloc[0]
            product_data = f"""
            نام محصول: {product_row.get('name_norm', '')}
            """
            logger.debug("📝 Scenario 7 | product_data=%s", product_data.strip())

            # ---- مرحله ۵: صدا زدن مدل برای پاسخ متنی ----
            answer = answer_image_with_data(image_b64, product_data)

            # ---- مرحله ۶: لاگ نهایی ----
            logger.info(
                "✅ Scenario 7 | chat_id=%s | answer='%s' | best_key=%s | best_dist=%s",
                req.chat_id, answer, best_key, best_dist
            )

            return ChatResponse(
                base_random_keys=[best_key],   # 👈 این تفاوت اصلی با تسک ۶
            )

        except Exception as e:
            logger.exception("❌ Scenario 7 | chat_id=%s | error=%s", req.chat_id, e)
            return ChatResponse(
                base_random_keys=[],
                member_random_keys=[]
            )
    # === Unsupported ===
    else:
        logger.warning("⚠️ Unsupported scenario=%s | chat_id=%s | query='%s'", scenario, req.chat_id, text)
        return ChatResponse(message="Unsupported scenario")
