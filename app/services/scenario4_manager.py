# # app/services/scenario4_manager.py
# import logging
# from typing import Dict, List, Optional, Tuple
# import re
# import numpy as np
# import pandas as pd

# from app.services.data_loader import get_products_df, get_members
# from app.services.single_product_matcher import (
#     preprocess_query_llm,
#     hybrid_search,
#     rerank_with_embeddings,
#     normalize_text,
# )

# logger = logging.getLogger("scenario4")

# # --- State in-memory per chat_id ---
# chat_states: Dict[str, dict] = {}
# MAX_TURNS = 5

# # --------- Public Entry Point ----------
# def handle_scenario4(chat_id: str, messages: List[dict]) -> dict:
#     """
#     messages: list of dicts like [{"type":"text","content":"..."}, ...]
#     Judge sends the full history each time. We keep a light state too.
#     """
#     state = chat_states.get(chat_id, {"turns": 0, "candidates": None, "last_q": None})
#     df_base = get_products_df()
#     df_members = get_members()

#     # last user text (latest message)
#     last_text = messages[-1]["content"].strip() if messages else ""

#     # First time → parse first user message and build candidate set
#     if state["candidates"] is None:
#         first_text = messages[0]["content"].strip() if messages else last_text
#         qinfo = preprocess_query_llm(first_text)
#         cand = hybrid_search(df_base, qinfo, limit=30)
#         if not cand.empty:
#             cand = rerank_with_embeddings(first_text, cand)
#         state["candidates"] = cand
#         state["turns"] = 0
#         state["last_q"] = None

#     else:
#         # If we asked a question previously, apply the user's answer to filter candidates
#         if state["last_q"] is not None:
#             state["candidates"] = _apply_answer_filter(state["candidates"], state["last_q"], last_text)

#     state["turns"] += 1
#     chat_states[chat_id] = state

#     # If no candidates at all → ask for more info (or fallback if out of turns)
#     if state["candidates"] is None or state["candidates"].empty:
#         if state["turns"] >= MAX_TURNS:
#             return {"message": "نتوانستم محصول دقیقی پیدا کنم.", "member_random_keys": None}
#         q = "لطفاً جزئیات بیشتری بگویید؛ مثلا برند، مدل یا ویژگی مهم (مثلاً فن‌دار/بی‌فن یا توان)."
#         state["last_q"] = {"type": "open"}
#         chat_states[chat_id] = state
#         return {"message": q, "member_random_keys": None}

#     # If exactly one base product → choose a single member (seller) and finish
#     if len(state["candidates"]) == 1:
#         base_row = state["candidates"].iloc[0]
#         member_key = _pick_best_member(base_row, df_members)
#         if member_key:
#             # End of dialogue per spec: single result in member_random_keys
#             return {"message": None, "member_random_keys": [member_key]}
#         else:
#             # No sellers available; ask to confirm alternative
#             if state["turns"] >= MAX_TURNS:
#                 return {"message": "برای این محصول فروشنده‌ای پیدا نشد.", "member_random_keys": None}
#             state["last_q"] = {"type": "open"}
#             chat_states[chat_id] = state
#             return {"message": "برای این مدل فروشنده‌ای نداریم؛ اگر ویژگی دیگری مدنظرتان است بفرمایید.", "member_random_keys": None}

#     # Multiple candidates → ask best discriminating question (if we still have turns)
#     if state["turns"] < MAX_TURNS:
#         qmeta, qtext = _generate_clarifying_question(state["candidates"])
#         state["last_q"] = qmeta
#         chat_states[chat_id] = state
#         return {"message": qtext, "member_random_keys": None}

#     # Out of turns → fallback: pick best candidate’s best seller
#     best_row = state["candidates"].iloc[0]
#     member_key = _pick_best_member(best_row, df_members)
#     if member_key:
#         return {"message": None, "member_random_keys": [member_key]}
#     return {"message": "نتوانستم به نتیجه قطعی برسم.", "member_random_keys": None}


# # ---------- Helpers: question generation & filtering ----------

# def _generate_clarifying_question(candidates: pd.DataFrame) -> Tuple[dict, str]:
#     """
#     Pick an attribute with high diversity to ask about.
#     Priority: brand → watt (power) → fan (فن‌دار/بی‌فن) → generic.
#     Returns (qmeta, question_text)
#     qmeta keeps the 'type' and 'options' to filter on next turn.
#     """
#     # 1) brand
#     if "brand" in candidates.columns:
#         brands = (
#             candidates["brand"]
#             .dropna()
#             .astype(str)
#             .str.strip()
#             .replace("", np.nan)
#             .dropna()
#         )
#         uniq = brands.value_counts()
#         if len(uniq.index) > 1:
#             top = uniq.index.tolist()[:3]
#             qmeta = {"type": "brand", "options": top}
#             opts_txt = " یا ".join(top[:2]) + (f" یا {top[2]}" if len(top) > 2 else "")
#             return qmeta, f"چه برندی مدنظرتان است؟ مثلاً {opts_txt}؟"

#     # 2) watt/power from name_norm
#     watt_bins = _extract_watts(candidates)
#     if len(watt_bins) > 1:
#         top = watt_bins[:3]
#         qmeta = {"type": "watt", "options": top}
#         opts_txt = "، ".join([f"{w} وات" for w in top])
#         return qmeta, f"چه توانی می‌خواهید؟ مثلاً {opts_txt}؟"

#     # 3) fan / no-fan heuristic on name_norm
#     fan_counts = _fan_variants(candidates)
#     if fan_counts.get("fan", 0) > 0 and fan_counts.get("no_fan", 0) > 0:
#         qmeta = {"type": "fan", "options": ["فن‌دار", "بی‌فن"]}
#         return qmeta, "مدل فن‌دار می‌خواهید یا بی‌فن؟"

#     # 4) generic
#     return {"type": "open"}, "آیا ویژگی خاصی مثل رنگ، اندازه یا مدل مدنظرتان است؟"


# def _apply_answer_filter(candidates: pd.DataFrame, last_q: dict, answer_text: str) -> pd.DataFrame:
#     if candidates.empty:
#         return candidates
#     ans = normalize_text(answer_text)

#     qtype = last_q.get("type")
#     options = last_q.get("options", [])

#     # brand filter
#     if qtype == "brand" and "brand" in candidates.columns:
#         # Try to match any listed brand with user's answer
#         matched = [b for b in options if normalize_text(str(b)) in ans]
#         if matched:
#             return candidates[candidates["brand"].astype(str).str.contains(matched[0], na=False, case=False)]
#         # also try free-form match against all brands
#         return candidates[candidates["brand"].astype(str).str.contains(ans, na=False, case=False)]

#     # watt filter
#     if qtype == "watt":
#         w = _match_watt_from_answer(ans, options)
#         if w is not None:
#             patt = rf"\b{int(w)}\s*وات\b|\b{int(w)}\s*w\b"
#             return candidates[candidates["name_norm"].str.contains(patt, case=False, na=False)]
#         # if user typed a number not in options, try to apply that number too
#         wfree = _extract_single_watt_from_text(ans)
#         if wfree is not None:
#             patt = rf"\b{int(wfree)}\s*وات\b|\b{int(wfree)}\s*w\b"
#             return candidates[candidates["name_norm"].str.contains(patt, case=False, na=False)]
#         return candidates

#     # fan filter
#     if qtype == "fan":
#         if "بی فن" in ans or "بی‌فن" in ans or "بدون فن" in ans:
#             patt = r"(بی\s*فن|بدون\s*فن)"
#             return candidates[candidates["name_norm"].str.contains(patt, case=False, na=False)]
#         if "فن" in ans:
#             # fan present but not 'no fan'
#             patt = r"\bفن\b"
#             # exclude explicit no-fan if present in text
#             rows = candidates[candidates["name_norm"].str.contains(patt, case=False, na=False)]
#             rows = rows[~rows["name_norm"].str.contains(r"(بی\s*فن|بدون\s*فن)", case=False, na=False)]
#             return rows
#         return candidates

#     # open → no strict filter
#     return candidates


# def _extract_watts(candidates: pd.DataFrame) -> List[int]:
#     """Parse watt values from name_norm and return most frequent ones."""
#     watts = []
#     series = candidates["name_norm"].fillna("").astype(str)
#     for s in series:
#         for m in re.finditer(r"\b(\d{2,4})\s*(وات|w)\b", s, flags=re.IGNORECASE):
#             try:
#                 val = int(m.group(1))
#                 if 20 <= val <= 4000:
#                     watts.append(val)
#             except:
#                 pass
#     if not watts:
#         return []
#     vc = pd.Series(watts).value_counts()
#     return vc.index.tolist()  # sorted by freq desc


# def _match_watt_from_answer(ans: str, options: List[int]) -> Optional[int]:
#     w = _extract_single_watt_from_text(ans)
#     if w is None:
#         return None
#     # snap to the closest listed option if options provided
#     if options:
#         return min(options, key=lambda x: abs(x - w))
#     return w


# def _extract_single_watt_from_text(text: str) -> Optional[int]:
#     m = re.search(r"\b(\d{2,4})\b", text)
#     if not m:
#         return None
#     try:
#         val = int(m.group(1))
#         return val if 20 <= val <= 4000 else None
#     except:
#         return None


# def _fan_variants(candidates: pd.DataFrame) -> dict:
#     series = candidates["name_norm"].fillna("").astype(str)
#     fan = series.str.contains(r"\bفن\b", case=False, na=False).sum()
#     no_fan = series.str.contains(r"(بی\s*فن|بدون\s*فن)", case=False, na=False).sum()
#     return {"fan": int(fan), "no_fan": int(no_fan)}


# def _pick_best_member(base_row: pd.Series, members_df: pd.DataFrame) -> Optional[str]:
#     """
#     From a base product row, pick exactly 1 seller key.
#     Strategy: min price if available, else first available.
#     """
#     members_field = base_row.get("members", None)

#     # normalize to list
#     member_keys: List[str] = []
#     if isinstance(members_field, (list, tuple)):
#         member_keys = list(members_field)
#     elif isinstance(members_field, np.ndarray):
#         member_keys = list(members_field.astype(str))
#     elif isinstance(members_field, str) and members_field.strip():
#         # sometimes a single key string
#         member_keys = [members_field.strip()]

#     if not member_keys:
#         return None

#     rows = members_df[members_df["random_key"].isin(member_keys)]
#     if rows.empty:
#         # fall back to the first key if metadata not found
#         return member_keys[0]

#     if "price" in rows.columns:
#         rows = rows.sort_values("price", ascending=True)
#     # ensure exactly one key
#     return str(rows.iloc[0]["random_key"])
