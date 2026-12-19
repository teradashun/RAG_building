import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-3.8-flash"
SYSTEM_PROMPT = "あなたは機械学習を専門とする大学教授です。"

response = client.models.generate_content(
    model=MODEL,
    contents="GNNについて説明してください。",
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT
    )
)

usage = response.usage_metadata

print("回答:", response.text)
print("入力トークン数:", usage.prompt_token_count)
print("出力トークン数:", usage.candidates_token_count)
print("思考トークン数:", usage.thoughts_token_count)
print("合計トークン数:", usage.total_token_count)