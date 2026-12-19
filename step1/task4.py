# 外部知識を与える実験

import os
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-3.8-flash"

document = """
オリオンAI研究室は2026年に設立された。
研究室のメンバーは18名である。
主な研究テーマは連合学習と画像認識である。
"""

question = "オリオンAI研究室のメンバーは何人ですか？"

# パターンA：外部知識なし
prompt_a = question

# パターンB：外部知識あり
prompt_b = f"""以下の参考資料に基づいて質問に回答してください。
資料に情報がない場合は、不明と回答してください。

参考資料：
{document}

質問：
{question}"""

def call(prompt: str) -> str:
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return response.text, response.usage_metadata

def show(label: str, prompt: str):
    text, usage = call(prompt)
    print("=" * 60)
    print(label)
    print("-" * 60)
    print("プロンプト:\n" + prompt)
    print("-" * 60)
    print("回答:", text)
    print(f"入力トークン: {usage.prompt_token_count} / "
          f"出力トークン: {usage.candidates_token_count} / "
          f"思考トークン: {usage.thoughts_token_count}")

def main():
    show("パターンA：外部知識なし", prompt_a)
    show("パターンB：外部知識あり", prompt_b)

if __name__ == "__main__":
    main()


"""
============================================================
パターンA：外部知識なし
------------------------------------------------------------
プロンプト:
オリオンAI研究室のメンバーは何人ですか？
------------------------------------------------------------
回答: 「オリオンAI研究室」について、実在の著名な研究機関や大学の研究室、または広く知られている作品（アニメ・ゲーム・小説など）の公式情報としては、該当する確定的なデータが見当たりませんでした。

もし特定の**小説・ゲーム・アニメなどの作品に登場する組織**や、**特定の大学・企業・プロジェクト・コミュニティ**のことでしたら、作品名や詳細な文脈を教えていただければ、改めてお調べいたします。
入力トークン: 12 / 出力トークン: 98 / 思考トークン: 389
============================================================
パターンB：外部知識あり
------------------------------------------------------------
プロンプト:
以下の参考資料に基づいて質問に回答してください。
資料に情報がない場合は、不明と回答してください。

参考資料：

オリオンAI研究室は2026年に設立された。
研究室のメンバーは18名である。
主な研究テーマは連合学習と画像認識である。


質問：
オリオンAI研究室のメンバーは何人ですか？
------------------------------------------------------------
回答: 18名です。
入力トークン: 79 / 出力トークン: 5 / 思考トークン: 113
"""