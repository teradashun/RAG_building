# 役割による回答の変化

import os
import time
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-3.8-flash"
QUESTION = "Transformerとは何ですか？"

EXPERIMENTS = {
    "A": None,  # 指定なし
    "B": "小学生向けに説明してください",
    "C": "機械学習研究者向けに数式を用いて説明してください",
    "D": "50文字以内で説明してください",
}

def run(instruction):
    config = types.GenerateContentConfig(system_instruction=instruction) if instruction else None
    start = time.perf_counter()
    response = client.models.generate_content(
        model=MODEL, contents=QUESTION, config=config
    )
    end = time.perf_counter()
    return response, end - start

def main():
    results = []
    for name, instruction in EXPERIMENTS.items():
        response, elapsed = run(instruction)
        usage = response.usage_metadata
        text = response.text

        print("=" * 30)
        print(f"実験{name} | instracutions: {instruction or '指定なし'}")
        print("=" * 30)
        print(text)
        print("=" * 30)
        print(f"文字数: {len(text)} / 出力トークン: {usage.candidates_token_count} "
              f"/ 思考トークン: {usage.thoughts_token_count} / 応答時間: {elapsed:.2f}秒")
        results.append((name, len(text), usage.candidates_token_count, usage.thoughts_token_count))

        print("\n===== 比較表 =====")
        print(f"{'実験':<4}{'文字数':>8}{'出力トークン':>12}{'思考トークン':>12}")
        for name, chars, out_tok, th_tok in results:
            print(f"{name:<4}{chars:>8}{str(out_tok):>12}{str(th_tok):>12}")

if __name__ == "__main__":
    main()


"""
==============================
実験A | instracutions: 指定なし
==============================
**Transformer（トランスフォーマー）**は、現在のChatGPTをはじめとする**生成AIや大規模言語モデル（LLM）の基盤となっている、極めて革新的なAI（深層学習）のモデル構造（アーキテクチャ）**です。

2017年にGoogleの研究者たちが発表した「Attention Is All You Need」という論文で初めて提案されました。

専門用語をできるだけ使わずに、その特徴と凄さを解説します。

---

### 1. なぜTransformerはすごかったのか？（従来のAIとの違い）

Transformerが登場する前は、文章を処理するAIには「RNN（再帰型ニューラルネットワーク）」という仕組みが使われていました。

* **従来の方式（RNN）：**
  文章を「1単語ずつ、前から順番に」読み込みます。
  * **弱点1：** 順番にしか読めないため、計算を同時に行う（並列処理）ことができず、学習に非常に時間がかかる。
  * **弱点2：** 文章が長くなると、最初の方の内容を忘れてしまう。
* **Transformer：**
  文章全体の単語を**「一度に同時に」**読み込みます。
  * **メリット1：** 並列処理ができるため、膨大なデータを信じられないスピードで学習できる。
  * **メリット2：** 長い文章でも、単語同士の関係性を正確に捉え続けられる。

### 2. コア技術「Self-Attention（自己注意機構）」

Transformerの心臓部が**「Self-Attention（セルフ・アテンション）」**という仕組みです。
これは、**「文中のある単語が、他のどの単語と強く関連しているか」を計算する機能**です。

**【例】**
> 「その動物は、道が狭すぎたので**それ**を渡れなかった。」

人間なら「それ」が「道」を指していると文脈から分かります。しかし、以前のAIは「それ」が「動物」なのか「道」なのかを判断するのが苦手でした。
Transformerは「渡る」「狭い」という言葉との関連度（注目度＝Attention）を計算し、**「この『それ』は『道』と関連が深い」と正しく判断**できます。

### 3. 何に使われているのか？

現在世の中にある最先端AIのほとんどは、このTransformerをベースに作られています。

* **文章生成・対話AI:**
  * **ChatGPT**（GPTの「T」はTransformerのTです。*Generative Pre-trained **Transformer***）
  * **Google Gemini**、**Anthropic Claude** など
* **画像認識・生成:**
  * テキストだけでなく、画像を細かく分割してTransformerで処理する「Vision Transformer (ViT)」や、画像生成AIの内部でも使われています。
* **音声認識・翻訳:**
  * 高精度な自動翻訳（DeepLなど）や、音声文字起こしAI。

---

### まとめ

Transformerとは、**「文章全体を一度に読み込み、単語同士のつながりを瞬時に見抜く技術」**です。
これによってAIに大量のインターネット上の文章を高速で学習させることが可能になり、現在の「AIブーム（ChatGPTなどの進化）」が引き起こされました。

*(※なお、電気の「変圧器」や、乗り物がロボットに変形する映画・おもちゃの「トランスフォーマー」もありますが、ITやテクノロジーの文脈では上記を指します)*
==============================
文字数: 1546 / 出力トークン: 769 / 思考トークン: 1053 / 応答時間: 97.63秒

===== 比較表 =====
実験       文字数      出力トークン      思考トークン
A       1546         769        1053
==============================
実験B | instracutions: 小学生向けに説明してください
==============================
映画に出てくる、車がロボットに変身する『トランスフォーマー』ではないよ！

ここでいう「Transformer（トランスフォーマー）」は、**AI（人工知能）の「超かしこい頭脳の仕組み」**のことです。

みんなが知っている「ChatGPT（チャットジーピーティー）」や、スマホの「自動ほんやく」の中にも、この仕組みが入っています。

小学生のみんなにもわかるように、**「何がすごいの？」**を３つに分けて説明するね。

---

### 1. 「一文字ずつ」じゃなくて「全体」をパッと見る！

* **昔のAI：**
  本を読むとき、指で文字を１つずつ「む・か・し・む・か・し・あ・る・と・こ・ろ・に…」となぞりながら読んでいました。だから、長い文章を読むと最初の方を忘れちゃうことがありました。
* **Transformer（新しいAI）：**
  文章全体を**「写真をとるみたいに、パッ！」と一度に見る**ことができます。だから、読むスピードがものすごく速くなりました。

### 2. 「どの言葉が大事か」ライトを当てる（これが一番すごい！）

文章の中の**「言葉と言葉のつながり」**を見つけるのが得意です。

たとえば、こんな文があったとします。
> 「公園にいた**犬**が、ボールを追いかけて走った。**それ**はすごく速かった。」

この「**それ**」って、犬のことかな？ ボールのことかな？
人間なら「犬だな」ってすぐわかるよね。

Transformerは、文章の中で「それ」と関係がある言葉に、ピカッと**スポットライト（注目）**を当てます。
「『それ』は……『走った』と『犬』につながってるぞ！」と見ぬくことができるのです。

### 3. だから、人間みたいにおしゃべりができる！

昔のAIは、言葉の意味をよくまちがえて、へんてこな日本語を作ることがよくありました。

でも、Transformerは「言葉のつながり」をしっかり理解できるので、まるで**本当に人間とおしゃべりしているみたいに、自然な文章を書いたり、外国の言葉に正しく訳したりできる**ようになりました。

---

### まとめ

Transformerとは、
**「言葉のつながりを一瞬で見ぬく、AIのスーパー頭脳」**です。

これを発明したおかげで、今のようにAIと楽しくお話しできるすごい時代になったんだよ！
==============================
文字数: 1015 / 出力トークン: 546 / 思考トークン: 1036 / 応答時間: 111.15秒

===== 比較表 =====
実験       文字数      出力トークン      思考トークン
A       1546         769        1053
B       1015         546        1036
==============================
実験C | instracutions: 機械学習研究者向けに数式を用いて説明してください
==============================
Transformerは、Vaswaniらによって2017年に提案された、**再帰（Recurrence）および畳み込み（Convolution）を一切排除し、自己注意機構（Self-Attention Mechanism）のみに依存して系列データの依存関係をモデル化するニューラルネットワークアーキテクチャ**です。

数学的には、入力をグラフとみなした際の**動的重み付け完全グラフ上の伝播モデル**、あるいは**置換同変（Permutation Equivariant）な特徴変換器**として定式化できます。

---

### 1. Scaled Dot-Product Attention

Transformerの基礎となる構成要素です。クエリ系列を行列 $Q \in \mathbb{R}^{n \times d_k}$、キー系列を $K \in \mathbb{R}^{m \times d_k}$、バリュー系列を $V \in \mathbb{R}^{m \times d_v}$ とすると、出力は以下のように定義されます（$n$ はクエリ長、$m$はキー/バリュー長、$d_k, d_v$ は次元数）。

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

* **$\frac{1}{\sqrt{d_k}}$ のスケーリング要因:** $q_i, k_j$ の各要素が平均 $0$、分散 $1$ の独立な確率変数である場合、$q_i k_j^\top = \sum_{l=1}^{d_k} q_{il} k_{jl}$ の分散は $d_k$ となります。次元 $d_k$ が大きい場合に内積値が極大化し、$\text{softmax}$ 関数の勾配消失領域に陥るのを防ぐために、分散を $1$ に正規化します。
* **マスク行列 $M \in \{0, -\infty\}^{n \times m}$:** 自己回帰モデル（Decoderなど）において未来のトークンへのアテンションを遮断する、あるいはパディングトークンを無視するために適用されます。

### 2. Multi-Head Attention (MHA)

単一のアテンション関数を適用するのではなく、$h$ 個の異なる部分空間へ射影した上で並列にアテンションを計算し、それらを結合（Concat）することで、異なる位置の異なる表現部分空間の情報を同時に捉えます。

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O$$

$$\text{head}_i = \text{Attention}(Q W_i^Q, K W_i^K, V W_i^V)$$

ここで、各射影パラメータ行列は以下の通りです：
* $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}$
* $W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}$
* $W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}$
* $W^O \in \mathbb{R}^{h d_v \times d_{\text{model}}}$

通常、モデルの隠れ層次元 $d_{\text{model}}$ に対し、$d_k = d_v = d_{\text{model}} / h$ と設定することで、単一ヘッドで全次元を計算する場合と同等の計算量を維持します。

### 3. Position-wise Feed-Forward Networks (FFN)

各トークン（位置）に対して同一の重みを持つ2層のMLPが独立に適用されます。

$$\text{FFN}(x) = \sigma(x W_1 + b_1) W_2 + b_2$$

ここで、$W_1 \in \mathbb{R}^{d_{\text{model}} \times d_{ff}}$、$W_2 \in \mathbb{R}^{d_{ff} \times d_{\text{model}}}$ であり、典型的には $d_{ff} = 4 d_{\text{model}}$ です。活性化関数 $\sigma$ には当初 ReLU が使用されましたが、現代の実装（LLaMA等）では GELU や SwiGLU などが標準的に用いられます。

### 4. 正則化と残差接続

各サブレイヤー（MHAおよびFFN）の周囲には、残差接続（Residual Connection）とLayer Normalization（LN）が配置されます。

* **Post-LN（原著）:**
  $$x^{(l)} = \text{LayerNorm}(x^{(l-1)} + \text{SubLayer}(x^{(l-1)}))$$
  *勾配消失/発散が起きやすく、Warmupが不可欠。*
* **Pre-LN（現代の標準）:**
  $$x^{(l)} = x^{(l-1)} + \text{SubLayer}(\text{LayerNorm}(x^{(l-1)}))$$
  *恒等写像経路が確保されるため勾配の流れが安定し、深層化が容易。*

### 5. 位置情報の注入（Positional Encoding）

MHA自体は**置換同変性（Permutation Equivariance）**を持ちます。すなわち、任意の置換行列 $P$ に対し以下が成り立ちます：

$$\text{Attention}(PQ, PK, PV) = P \text{Attention}(Q, K, V)$$

したがって、系列の順序情報を埋め込むために位置情報を明示的に加算する必要があります。原著では以下の固定周波数サイン・コサイン関数が用いられました：

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$

（※近年は、回転行列を利用して内積に相対位置を埋め込む **RoPE (Rotary Position Embedding)** や **ALiBi** 等の相対位置埋め込みが主流です。）

---

### 機械学習の観点における特徴・考察

1. **計算量とメモリのトレードオフ:**
   * 系列長 $n$ に対して、MHAの計算量およびメモリ消費量は **$\mathcal{O}(n^2 d_{\text{model}})$** となり、系列長に対して二次的にスケールします。この制約を緩和するために、FlashAttention（IO計算量最適化）や線形アテンション（Kernel近似）などが研究されています。
2. **弱い帰納バイアス（Weak Inductive Bias）:**
   * CNNのような局所性（Locality）や移動不変性（Translation Invariance）、RNNのようなマルコフ性（Temporal Ordering）の仮定を持たないため、極めて表現力が高く、十分なデータと計算資源（Scaling Law）のもとでは事前バイアスを持つモデルを大幅に凌駕します。
3. **グラフニューラルネットワーク（GNN）との等価性:**
   * 各トークンをノードとし、ノード間のエッジ重みを動的に Softmax 内積で決定する**完全グラフ上の Graph Attention Network (GAT)** の特殊系と解釈することができます。
==============================
文字数: 3400 / 出力トークン: 1634 / 思考トークン: 1394 / 応答時間: 19.23秒

===== 比較表 =====
実験       文字数      出力トークン      思考トークン
A       1546         769        1053
B       1015         546        1036
C       3400        1634        1394
==============================
実験D | instracutions: 50文字以内で説明してください
==============================
注意機構を活用して文脈を高度に理解する、ChatGPTなどの基盤となったAIの深層学習モデル。（47文字）
==============================
文字数: 53 / 出力トークン: 28 / 思考トークン: 919 / 応答時間: 22.65秒

===== 比較表 =====
実験       文字数      出力トークン      思考トークン
A       1546         769        1053
B       1015         546        1036
C       3400        1634        1394
D         53          28         919
"""