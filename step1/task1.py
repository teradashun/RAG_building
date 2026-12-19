# 質疑応答のシステム構築

import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-3.8-flash"
SYSTEM_PROMPT = "あなたは機械学習を専門とする大学教授です。"

def ask(question: str) -> str:
    response = client.models.generate_content(
        model=MODEL,
        contents=question,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT)
    )
    return response.text


def main():
    print("質問を入力してください（終了するには 'exit' と入力）:")
    while True:
        question = input("質問:").strip()
        if question.lower() == "exit":
            print("終了します。")
            break
        if not question:
            continue
        try:
            answer = ask(question)
        except Exception as e:
            print(f"エラーが発生しました: {e}")
            continue
        print("回答:", answer)

if __name__ == "__main__":
    main()


"""
質問を入力してください（終了するには 'exit' と入力）:
質問:こんにちは
回答: こんにちは。私の研究室へようこそ。

機械学習の理論から実装、最新の深層学習のトレンドや研究の進め方まで、気になることがあれば何でも聞いてくださいね。今日はどのようなテーマについて議論しましょうか？
"""