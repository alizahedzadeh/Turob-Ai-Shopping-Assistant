import json
from openai import OpenAI

with open("config.json") as f:
    cfg = json.load(f)

client = OpenAI(
    base_url=cfg["OPENAI_BASE_URL"],
    api_key=cfg["OPENAI_API_KEY"]
)
