# Fluctuation-based Adaptive Structured Pruning for Large Language Models

**著者**：Yongqi An，Xu Zhao，Tao Yu，Ming Tang，Jinqiao Wang（全員が Institute of Automation, Chinese Academy of Sciences の Foundation Model Research Center．An・Yu・Tang・Wang は University of Chinese Academy of Sciences の School of artificial intelligence を，Zhao は Objecteye Inc. を，Wang は Wuhan AI Research と Objecteye Inc. も兼ねる）
**掲載**：Proceedings of the AAAI Conference on Artificial Intelligence（AAAI 2024）．arXiv:2312.11983 v1 2023-12-19（arXiv の Comments は "Accepted to AAAI 2024"）
**原文**：[arXiv](https://arxiv.org/abs/2312.11983)・コード [CASIA-IVA-Lab/FLAP](https://github.com/CASIA-IVA-Lab/FLAP)

**入力の各チャネルが試料ごとにどれだけ揺らぐか（標本分散）に，そのチャネルにつながる重みの列のノルムの二乗を掛けて重要度とし，層とモジュールごとに標準化してから全体で一度に並べて削り，削ったチャネルの平均を定数のバイアスとして足し戻す．再学習なしで，LLaMA-7B の 20% を削ると7つの分類課題の平均正解率は 63.25 から 62.08 に，50% では 50.37 に下がる．**

## 位置づけ

著者は，LLM の再学習の要らない枝刈りはほとんどが非構造化枝刈りで，専用のハードウェアが無いと速くならないとし，再学習の要らない**構造化**枝刈りを提案する（要旨）．比べる相手は [llm-pruner.md](llm-pruner.md)（Ma ら）と，Wanda を構造化枝刈りへ広げた Wanda-sp である．LLM-Pruner については，LoRA の微調整に頼るので計算の重さと枝刈りの効果の間に難しい兼ね合いが生じ，大きなモデルへの使い道が限られる，と述べる（序論）．

研究文書は本論文を引いていない．本論文は，勾配を使わず順伝播だけで計算できる重要度（活性の揺らぎ）と，削った分を定数で補う手続きを与える．一方，削る割合を層とモジュールごとに変える（全体で並べる）ことを手法の柱に置いており，この点は，全層で同じ割合に削る研究文書 §8.6 の設計と食い違う．

## 主張

1. **LLM の隠れ状態には，試料をまたいでほとんど変わらないチャネルがある**（"certain channels of hidden state features exhibit structured sample stability"，序論・Figure 2）．著者は，これを LLM で見出したのは本論文が最初だとする（貢献の第1項）．
2. そのようなチャネルは，削っても出力の変化を平均値（baseline value）で埋め合わせられる．ゆえに，**揺らぎの小さいチャネルから削り，平均値をバイアスとして足せばよい**（Structured Fluctuation Metric・Baseline Bias Compensation の節）．
3. **層とモジュールをまたいで重要度の大きさが大きく違うので，標準化してから全体で並べる必要がある**（Adaptive Structure Search の節，Figure 3）．
4. 再学習なしで，LoRA で回復させた LLM-Pruner を上回る（要旨・Table 1・Table 2）．著者は結論で "bias compensation can largely replace retraining or parameter efficient fine-tuning (PEFT)" と述べる．

## 手法

記号：第 $\ell$ 層の線形層の入力を $\mathbf{X}^\ell$（形は $(N, C_{in}, L)$．$N$ は試料，$L$ は系列の次元），重みを $\mathbf{W}^\ell$（形は $(C_{out}, C_{in})$），入力チャネルを残すかを表すマスクを $\mathbf{M}^\ell \in \mathbb{R}^{C_{in}}$ とする．削る単位は重みの**列**（入力チャネル $j$ につながる $\mathbf{W}^\ell_{:,j}$）である．注意のモジュールでは，入力チャネルを "group_size=128" のようなまとまりで削る（Preliminaries）．

### 削った分を補うバイアス（Baseline Bias Compensation，式 2–4）

出力は残す部分と削る部分に分かれる：$\mathbf{W}^\ell\mathbf{X}^\ell = (\mathbf{M}^\ell \odot \mathbf{W}^\ell)\mathbf{X}^\ell + ((1-\mathbf{M}^\ell) \odot \mathbf{W}^\ell)\mathbf{X}^\ell$（式 2）．チャネル $j$ の平均（baseline value）を，全試料・全トークンで

$$
\overline{\mathbf{X}}^\ell_{:,j,:} = \frac{1}{NL}\sum_{n=1}^{N}\sum_{k=1}^{L}\mathbf{X}^\ell_{n,j,k}
$$

と取り（式 3），削るチャネルの寄与をこの平均で置き換えたものを，線形層のバイアスとして足す（式 4）：

$$
\mathbf{B}^\ell_0 = \mathbf{W}^\ell\left((1-\mathbf{M}^\ell) \odot \overline{\mathbf{X}}^\ell\right), \qquad \mathbf{W}^\ell\mathbf{X}^\ell \approx (\mathbf{M}^\ell \odot \mathbf{W}^\ell)\mathbf{X}^\ell + \mathbf{B}^\ell_0
$$

$\mathbf{B}^\ell_0$ は長さ $C_{out}$，$\overline{\mathbf{X}}^\ell$ は長さ $C_{in}$ のベクトルである．著者は，このバイアスをランク $r = 1$ の低ランクの成分とみなせ，LoRA の微調整と似た働きをすると述べる（Remark）．

### 重要度：揺らぎの指標（Structured Fluctuation Metric，式 5）

各入力チャネルを平均値で置き換えたときの出力の $\ell_2$ 誤差を直接測るのは LLM には重すぎるので，その近似として，入力の各チャネルの標本分散に重みの列のノルムの二乗を掛ける：

$$
\mathbf{S}^\ell_{:,j} = \frac{1}{N-1}\sum_{n=1}^{N}\left(\mathbf{X}^\ell_{n,j,:} - \overline{\mathbf{X}}^\ell_{:,j,:}\right)^2 \cdot \|\mathbf{W}^\ell_{:,j}\|_2^2
$$

$\frac{1}{N-1}\sum(\cdot)^2$ は $N$ 個の較正用の試料での第 $j$ チャネルの標本分散で，$N-1$ で割るのは Bessel の補正である．式 5 の $\mathbf{X}^\ell_{n,j,:}$ は長さ $L$ のトークンの並びであり，式はトークンの次元をどう畳むか（和か平均か）を明記していない．付録 B.2 の Algorithm 1 の3行目は同じ量を $\sum_{n=1}^{N}\|\mathbf{X}^\ell_{n,j,:} - \overline{\mathbf{X}}^\ell_{:,j,:}\|_2 \cdot \|\mathbf{W}^\ell_{:,j}\|_2$ と書き，$1/(N-1)$ も二乗も無い——**本文の式 5 と Algorithm 1 は一致しない．** 平均と分散は Welford の方法で逐次に更新する（付録 B.2，式 8・9）．

揺らぎの小さいチャネルは，削っても平均値で埋め合わせられるので重要度が低い，というのが著者の読みである（"This low fluctuation indicates that if their corresponding input feature channels are pruned, the resulted change in the output feature map can be effectively counterbalanced by the baseline value"）．著者はこれを，OBS・SparseGPT の系統の「回復しやすさ」（easy-recoverability）の指標と位置づけ，Wanda の系統の「損傷の小ささ」（low-damage）の指標と区別する（Local Pruning Metric Challenges）．

### 層とモジュールをまたぐ並べ方（Adaptive Structure Search，式 6・Algorithm 1）

指標の大きさは層とモジュールで大きく違う（Figure 3 は層ごと・モジュールごとの指標の平均を示す）．そこで，**層ごと・モジュールごとに**指標の分布を平均 0・分散 1 に標準化する（式 6）：

$$
\widehat{\mathbf{S}}^\ell_{:,j} = \left(\mathbf{S}^\ell_{:,j} - \mathbb{E}[\mathbf{S}^\ell_{:,j}]\right) \Big/ \left(\mathbb{E}\left[\left[\mathbf{S}^\ell_{:,j} - \mathbb{E}[\mathbf{S}^\ell_{:,j}]\right]^2\right]\right)^{\frac{1}{2}}
$$

（期待値は，その層・そのモジュールの列についての平均と読める．Algorithm 1 の5行目は注意 $a$ と MLP $m$ を別々に標準化する．）標準化した指標を全層・全モジュールで連結し（$\widehat{\mathbf{S}} \leftarrow \mathrm{Concat}(\widehat{\mathbf{S}}^\ell_a, \widehat{\mathbf{S}}^\ell_m)$），全体の削る割合 $p$ で一度に閾値を決める（$\mathbf{M} \leftarrow \mathrm{TopKMask}(\widehat{\mathbf{S}}, p \cdot \mathrm{Size}(\mathbf{M}))$，Algorithm 1 の7行目）．結果として，**層とモジュールごとに削る割合が変わる**（Figure 1 の ③）．著者は，標準化した指標は置き換えによる出力の「相対的な」変化を表すので，全体で一つの探索に向く，と説明する．$p$ が何の割合（パラメタ数か，マスクの要素数か）かを，本文は Algorithm 1 の $p \cdot \mathrm{Size}(\mathbf{M})$ 以上には定めていない．

**層を削らずに残す規則は無い．** どの層もこの全体の並べ方に入る．

### 注意ヘッドの扱い（付録 B.2 "Group pruning of attention heads"）

- 注意のモジュールは行や列を直接は削れず，**ヘッド**の粒度で削る必要がある．指標はまず列ごとに，層ごと・モジュールごとに計算して標準化し，**標準化の後で，同じヘッドに対応する隣り合う列の指標を集約する**（"we aggregate the importance scores of neighboring weight columns that correspond to the same head"）．集約が和か平均かは書かれていない．
- 注意ヘッド1本を削るのと MLP のニューロン1本を削るのとでは減るパラメタの数が違うので，正規化の係数（"e.g., 512 / 3"）で，同じ数の要素を削るときの重要度を比べられるようにする．この係数の導き方は書かれていない．
- 指標を計算する「重みの列」が，注意と MLP のどの線形層（出力射影か，down の射影か）の列なのかを，本文は名指ししていない．Figure 1 の ③ は，バイアス $\mathbf{B}^\ell_0$ を各注意と MLP のモジュールの出力に足す形で描く．列を削ったときに Query・Key・Value や gate・up の射影のどの行を一緒に削るかも，本文は書いていない．

### 回復

再学習はしない．回復は式 4 のバイアスだけで，枝刈りとバイアスの計算に要るのは較正用の試料の順伝播1回である（序論）．LLaMA-7B の枝刈り全体は1枚の GPU で3–5分で終わる（Robustness to Calibration Samples）．

## 実験設定

| | |
| --- | --- |
| モデル | LLaMA-7B／13B／30B／65B，Vicuna-7B（付録 A） |
| 較正用の試料 | 既定は 1,024 件（Robustness to Calibration Samples）．既定のデータセットは本文に明記されていないが，付録 C.3 の Table 7 で C4 を使った行が Table 2 の 50% の FLAP の行と同じ値である．系列の長さは書かれていない |
| 評価 | WikiText2 の検証集合の perplexity と，7つの常識推論の分類課題（BoolQ，PIQA，HellaSwag，WinoGrande，ARC-easy，ARC-challenge，OpenbookQA）の零ショットの正解率．lm-evaluation-harness（付録 A） |
| 比べる相手 | Wanda-sp（Wanda の重要度を列のまとまりに広げたもの，付録 B.1 式 7）と LLM-Pruner（LoRA ありと無し）．SparseGPT も構造化に直そうとしたが，妥当な結果が得られなかった（付録 A） |
| 計算 | 40GB の A100 1枚，16 ビット浮動小数点で読み込む．標準化と閾値の決定は CPU で行う（付録 B） |

## 結果

### 削る割合ごとの perplexity（WikiText2，Table 1）

| 削る割合 | 手法 | 7B | 13B | 30B | 65B |
| --- | --- | --- | --- | --- | --- |
| 0% | Dense | 12.62 | 10.81 | 9.11 | 8.21 |
| 20% | Wanda-sp | 22.12 | 16.83 | 11.66 | 11.76 |
| 20% | LLM-Pruner | 19.77 | 16.01 | - | - |
| 20% | LLM-Pruner（LoRA あり） | 17.37 | 15.18 | - | - |
| 20% | FLAP | 14.62 | 13.66 | 10.86 | 9.79 |
| 30% | Wanda-sp | 38.88 | 22.89 | 14.90 | 14.64 |
| 30% | FLAP | 17.62 | 15.65 | 12.49 | 10.90 |
| 50% | Wanda-sp | 366.43 | 160.49 | 67.46 | 42.85 |
| 50% | LLM-Pruner | 112.44 | - | - | - |
| 50% | LLM-Pruner（LoRA あり） | 38.12 | - | - | - |
| 50% | FLAP | 31.80 | 24.20 | 19.36 | 15.30 |

本文は 50% の LLM-Pruner を 130.97，LoRA の後に 39.02 と書いており，Table 1 の 112.44・38.12 と合わない（原文のとおり）．

### 削る割合ごとの零ショットの正解率（LLaMA-7B，Table 2）

| 削る割合 | 手法 | 平均 |
| --- | --- | --- |
| 0% | LLaMA-7B | 63.25 |
| 20% | Wanda-sp | 63.35 |
| 20% | LLM-Pruner | 56.82 |
| 20% | LLM-Pruner（LoRA あり） | 60.07 |
| 20% | FLAP | 62.08 |
| 50% | Wanda-sp | 37.83 |
| 50% | LLM-Pruner | 41.58 |
| 50% | LLM-Pruner（LoRA あり） | 48.98 |
| 50% | FLAP | 50.37 |

- LLaMA-13B の 20% では，64.97 から FLAP 64.52，LLM-Pruner（LoRA あり）64.02（付録 C.1，Table 5）．Vicuna-7B の 20% の perplexity は 16.11 から FLAP 17.99，LLM-Pruner（LoRA あり）18.97（付録 C.2，Table 6）．
- 削る割合を変えると（Figure 4 の横軸は 0–0.5），FLAP は割合が上がっても性能を安定して保ち，Wanda-sp は急に落ちる．値は図にだけある．

### 指標と並べ方の比べ合い（LLaMA-7B，50%，WikiText2 の perplexity，Table 3）

並べ方は四つ：UL-UM（層もモジュールも一様．Wanda のような非構造化枝刈りの形），UL-MM（層は一様，モジュールの割合は手で決める），AL-MM（層は適応，モジュールは手で決める），AL-AM（層もモジュールも適応．FLAP）．どれもバイアスの補償を含む．手で決めたモジュールの割合の値は書かれていない．

| 指標 | UL-UM | UL-MM | AL-MM | AL-AM |
| --- | --- | --- | --- | --- |
| WIFN：$\sum_{i=1}^{C_{out}}\|\mathbf{X}^\ell_j\|_2 \cdot \lvert\mathbf{W}^\ell_{ij}\rvert$（損傷の小ささ） | 84.79 | 128.75 | 34.50 | 34.09 |
| IFV：$\frac{1}{N-1}\sum_n(\mathbf{X}^\ell_{n,j,:} - \overline{\mathbf{X}}^\ell_{:,j,:})^2$（入力の分散だけ） | 55.41 | 48.87 | 35.72 | 33.33 |
| WIFV：式 5（FLAP） | 57.57 | 38.31 | 34.82 | 31.80 |

- どの指標でも AL-AM が最も良い．著者はこれを適応的な構造の探索の有効さの裏づけとする．
- **層もモジュールも一様に削る UL-UM では，三つの指標のうち IFV が最も良く（55.41），WIFV は 57.57 である．** 適応的に並べると WIFV が最も良い．著者は，指標ごとに長所と短所があり，WIFV が全体の構造に最もよく適応した，と述べる．

### バイアスの補償と較正用の試料（Figure 5・6）

- バイアスの補償は枝刈りによる劣化を大きく和らげ，その効果は削る割合が上がるほど大きい（Figure 5．値は図にだけある）．
- 較正用の試料を増やすほど性能が上がる（Figure 6．50% の LLaMA-7B の WikiText2 の perplexity．図の横軸は 4 件から 2,048 件）．
- 較正用のデータを C4 と WikiText2 で替えると，零ショットの平均正解率は約 ±1% 動く（付録 C.3．Table 7 では 50.37 対 48.33）．

### 速さ（Table 4）

LLaMA-7B（6.74B，25.84 tokens/s）が，20% で 5.07B・33.90 tokens/s（31% 増），50% で 3.26B・42.88 tokens/s（66% 増）になる．本文はこの段落で，20% でパラメタを 52% 減らし速さを 66% 上げ，50% で 25% 減らし 31% 上げる，と書いており，Table 4 と合わない（原文のとおり）．

### 冗長さについて

- 序論は，枝刈りの二つの面を "discovering redundancy and recovering performance" とし，構造化枝刈りに要る第一の条件を "a structured importance metric to discover structured redundancy" とする．本論文の指標が冗長と見なすのは，**試料をまたいで値がほとんど変わらないチャネル**（平均値で置き換えられるチャネル）である．
- 冗長さそのものの量を測ってはいない．冗長さに触れる観察は一つで，20% の Wanda-sp の零ショットの平均（63.35）が元のモデル（63.25）を上回ったことから，"This suggests the presence of structured redundancy within LLMs that can be pruned away without necessitating retraining" と述べる（Zero-shot Tasks Performance）．

## 本研究との関わりと限界

研究文書 §8.6 は，言語側の32層すべてで，注意ヘッドと MLP の中間のニューロンを同じ割合で削り，層の数と隠れ次元 960 は保ち，削った後は1エポックの学習で回復させる設計である．そのまま使えること・こちらで決めねばならないこと・当てはまらないことは，この設計に照らして分ける．

### 著者が明記した限界

本文に限界を述べる節は無い．結論は，低い・中程度の圧縮率で性能を保つ点を強調する（"Especially worth noting is the efficacy of FLAP in upholding model performance at both low and medium compression rates"）．較正用のデータの選び方が課題ごとの汎化に効くことは付録 C.3 で述べる．

### 原典が扱っていない点

- **grouped-query attention は扱っていない．** 本文と付録に grouped-query・key-value head の語は無い．注意ヘッドの扱いは，同じヘッドに対応する隣り合う列の指標を集約するところまでで（付録 B.2），Key・Value の射影をどう削るかは書かれていない．
- **VLM・画像の入力は扱っていない．** 対象は LLaMA 系と Vicuna のテキストの言語モデルである．指標の大きさが層とモジュールで違うことの引用先に，vision-language transformer の枝刈り（UPop，Shi ら）を挙げるだけである．
- **削った後に再学習することは扱っていない．** 再学習なしが手法の前提であり，バイアスの補償の後に学習したときにどうなるか，冗長さが戻るかは，本論文の範囲の外である．
- **層ごとに同じ割合で削る形は，手法としては扱っていない．** Table 3 の UL-UM（層もモジュールも一様）の比べ合いだけがある．

### そのまま使えること

- **重要度の式．** 式 5 は，順伝播だけで，入力チャネルごとの標本分散と重みの列のノルムから計算できる．勾配が要らないので，生成型の VLM でも，言語側の各線形層の入力を記録すれば計算できる．
- **層とモジュールの中での順位．** 設計のとおり各層・各モジュールで同じ割合を削るなら，層の中で並べるだけなので，式 6 の標準化は順位を変えない（標準化は層とモジュールの中での単調な変換である）．

### こちらで決めねばならないこと

研究文書 §8.6 は，残す部品を Michel らの重要度（[sixteen-heads.md](sixteen-heads.md)）で選ぶと決めた．次の項のうち，§8.6 の決定を書いていないものは，本論文の手法を採るなら決めることである．

- **どの線形層の列で測るか．** 原典は名指ししていない．SmolVLM の MLP の中間のニューロンに当てるなら，down の射影（入力 2560）の列が自然な候補であり，注意ヘッドに当てるなら，出力射影（入力 960＝15 ヘッド×64）の列を 64 本ずつまとめることになる．これはこちらの選択である．
- **grouped-query attention の KV ヘッドの扱い．** 出力射影の列で測ると，まとまりはクエリヘッド（15 本）になる．KV ヘッド（5 本）は出力射影に直接つながらないので，この指標は KV ヘッドの重要度を与えない．クエリヘッドだけを削って KV ヘッドを残すか，KV ヘッドを共有する3本のクエリヘッドの指標を集約して KV ヘッドごとに削るかを，こちらで決める．同じヘッドの列の指標を和で集約するか平均で集約するかも決める．
- **割合の刻み．** 残す割合 75／50／25／12.5%（研究文書 §8.6）は，MLP の 2560 本では割り切れるが，クエリヘッド 15 本・KV ヘッド 5 本では割り切れない．丸め方を決める．研究文書 §8.6 は，クエリヘッドを単位とし，四捨五入して 11／8／4／2 本を残すと決めた．
- **トークンの次元の畳み方と，どのトークンを入れるか．** 式 5 と Algorithm 1 が一致しないので，どちらに従うかを決める．SmolVLM では入力に画像のトークンと文字のトークンが並ぶので，平均と分散を全トークンで取るか，文字のトークンだけで取るかも決める．較正用の試料（何を何件）も決める．
- **バイアスの補償を使うか．** 手元の SmolVLM-500M-Instruct の設定では，言語側の注意と MLP の線形層はバイアスを持たない（`attention_bias: false`，`mlp_bias: false`）．補償を使うなら，出力射影と down の射影にバイアスを足す変更になる．設計は削った後に1エポック学習するので，補償を入れるかどうかで回復の出発点が変わる．

### 当てはまらないこと

- **層ごとに割合を変える探索（AL-AM）．** 本論文の性能の多くはこの探索に支えられている（Table 3 で，WIFV は UL-UM で 57.57，AL-AM で 31.80）．設計は層ごとに同じ割合を削るので，FLAP の手法の柱の一つを使わないことになる．そのとき FLAP の指標が他の指標より良いとは，本論文からは言えない（UL-UM では IFV が最も良い）．
- **再学習なしの前提．** 本論文の回復はバイアスだけで，設計の1エポックの学習とは違う．本論文の数値は再学習なしの値であり，学習した後の差は示されていない．
- **本論文の数値を本研究の見込みに使うこと．** モデル（LLaMA 系の 7–65B），評価（perplexity と零ショットの分類）が違う．
- **冗長さを削り尽くすこととの対応．** 本論文が冗長と見なすのは，試料をまたいでほとんど変わらないチャネルである．研究文書 §8.6 の言う冗長さ（答えに要る計算を，整合したベクトルを経ない別の部品でも担えること）とは別の性質であり，本論文はそれを測っていない．

---

**確認**：2026-12-12．arXiv の abs ページ（題・著者・版の履歴 v1 のみ・Comments "Accepted to AAAI 2024"）と，arXiv の PDF v1（14頁．本文，参考文献，付録 A–C）を取得した．PDF を pdftotext でテキスト化して本文と付録の全文を読み，式 2–6 と Figure 1・2・3 は 3–4頁を，付録の式 7 と Algorithm 1・式 8・9 は 10–11頁を画像にして確かめた．本文書の書誌・数値・逐語引用・表の番号を，そのテキストと画像に一件ずつ照らした．AAAI の本文に節番号は無いので，節は見出しの名で示した．Figure 3–6 の点や棒から値は読み取っておらず，本文に書かれたことだけを書いた．**読めていないもの**：AAAI の proceedings 版（巻・号・頁は確かめていない）．arXiv の HTML 版．公開コード（どの線形層の列で測るか，ヘッドの列をどう集約するか，トークンの次元をどう畳むかの実装は見ていない）．本研究についての記述は，研究文書（`.claude/context.md`）§8.6 と，手元の SmolVLM-500M-Instruct の設定（ヘッドの数・中間の次元・線形層のバイアスの有無）に照らした．
