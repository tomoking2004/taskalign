# MULTIFLOW: Shifting Towards Task-Agnostic Vision-Language Pruning

**著者**：Matteo Farina，Massimiliano Mancini，Elia Cunegatti，Giovanni Iacca（トレント大学），Gaowen Liu（Cisco Research），Elisa Ricci（トレント大学，Fondazione Bruno Kessler）
**掲載**：IEEE/CVF Conference on Computer Vision and Pattern Recognition（CVPR 2024．arXiv の Comments による）．arXiv:2404.05621 v1 2024-04-08
**原文**：[arXiv](https://arxiv.org/abs/2404.05621)・[コード](https://github.com/FarinaMatteo/multiflow)

**事前学習済みの視覚言語モデルを，後で fine-tune する未知の複数タスクに向けて1回だけ削るとき，重みの大きさに，その重みがつなぐ入力側と出力側のニューロンの活性の強さを掛けた量で重みを選び，層ごとに残す数は視覚・言語・融合のモダリティごとの重みの大きさの分布から決めると，既存の枝刈りの手法と並ぶか上回る．削るのは個々の重み（非構造化）である．**

## 位置づけ

既存の VLM 向けの枝刈り（UPop，EfficientVLM）は下流タスクのデータを使って削るので，タスクが変わるたびに削り直す必要がある（§1）．本論文はこれに対し，事前学習済みの VLM を一度だけ削り，その疎なモデルを未知の複数タスクに fine-tune して使う問題を **Task-Agnostic Vision-Language Pruning（TA-VLP）** として定め，その最初の手法として MULTIFLOW を提案する．同時に，8つの枝刈りの手法を2つの VLM・3つのタスク・3つの削る割合で比べるベンチマークを示す．

研究文書は本論文を引いていない．研究文書 §8.6 は，残す注意ヘッドとニューロンの基準を，構造化枝刈りの原典を調べて選んだ．本論文の削る単位は個々の重みであり，構造化への拡張は付録 D で今後の方向として挙げられるだけである．本研究に関わるのは，ニューロン単位の重要度（式 4・5）の定義と，層・モダリティへの割合の配り方とその理由，モデルやタスクによって削れる度合いが違うという観察である．

## 主張

1. **TA-VLP を定式化する**——要旨："Given a pretrained VLM, the goal is to find a unique pruned counterpart transferable to multiple unknown downstream tasks."
2. **MULTIFLOW は勾配を使わない枝刈りで，二つの要素を持つ**——要旨："(i) the importance of a parameter is expressed in terms of its magnitude and its information flow, by incorporating the saliency of the neurons it connects; and (ii) pruning is driven by the emergent (multimodal) distribution of the VLM parameters after pretraining."
3. **大半の場合で既存の手法を上回る**——要旨："MULTIFLOW outperforms recent sophisticated, combinatorial competitors in the vast majority of the cases"．
4. 削ったモデルと削らないモデルの差はまだ大きい（§7 "our results highlight a large gap between the dense model and its pruned counterpart"）．

## 手法

### 問題の定め方（§3，式 1–3）

事前学習済みの VLM $f$ のパラメタ $\Theta \in \mathbb{R}^n$ に二値のマスク $\mathbf{m}$ を掛け，残すパラメタの数を $\lVert\mathbf{m}\rVert_0 = k$ とする．タスク固有の枝刈りはタスク $t$ のデータ $\mathcal{D}_t$ と基準 $\mathcal{C}_t$ でマスクを作るが（式 1），TA-VLP は**汎用のデータ $\mathcal{D}_g$ と汎用の基準 $\mathcal{C}_g$** で作る（式 3）．$\mathcal{D}_g$ は事前学習データ $\mathcal{D}_p$ よりずっと小さいとする（$|\mathcal{D}_g| \ll |\mathcal{D}_p|$）——目的は小さなモデルを一から学習し直すことではなく，既存の VLM を効率よく削ることだからである．

### 重みの重要度：情報の流れ（§4.1，式 4–6）

線形層を，入力ノード $L$ と出力ノード $R$ を結ぶ完全二部グラフとみなし，辺 $e_{lr}$ が重み $\theta_{lr}$ に当たる．重みの重要度を，辺の重み・入力ノードの重要度・出力ノードの重要度の三つで決める．

- **辺の重要度**：$I(e_{lr}) = |\theta_{lr}|$．
- **入力ノードの重要度**——すべての出力ノードへ送る信号の平均の強さ（"the average strength of the signal it emits towards all output neurons"）：

$$
S(l) = \frac{1}{|R|}\sum_{r\in R} \lVert\mathbf{a}_l\rVert_2 \cdot |\theta_{lr}|
$$

- **出力ノードの重要度**——受け取る信号の平均の強さ（"the average strength of the signals it receives"）：

$$
S(r) = \frac{1}{|L|}\sum_{l\in L} \lVert\mathbf{a}_l\rVert_2 \cdot |\theta_{lr}|
$$

ここで $\mathbf{a}_l \in \mathbb{R}^N$ は入力ノード $l$ への $N$ 個の活性を集めたベクトルで，そのノルムは較正データ $\mathcal{D}_g$ の上で見積もる（Wanda と同様，と著者は書く）．大きさとノルムを使うのは符号の食い違いで重要度を誤らないためである．順伝播だけで済み，勾配を計算するよりずっと速い．

- **重みの最終の重要度**——$l$ から $r$ への経路の重要度：

$$
S(\theta_{lr}) = S(l)\cdot I(e_{lr})\cdot S(r) = S(l)\cdot|\theta_{lr}|\cdot S(r)
$$

$S(l)$ と $S(r)$ はノード（ニューロン）ごとの量であり，付録 C.2 は式 6 を "an explicit formulation for neuron-level importance as well as for the importance of individual connections" と呼ぶ．

### 層とモダリティへの配り方（§4.2，式 7・8）

式 6 の重要度で全体から上位 $k$ を残すと偏りが生じる，と著者は述べる．

- **層の深さによる偏り**：深い層は前の層から大きさを溜めるので重要度が大きく食い違い，浅い層を削りすぎて layer collapse を起こす恐れがある（Tanaka ら）．
- **モダリティによる偏り**：層によって入力のモダリティが違うのに，情報がどのモダリティにも等しく流れると仮定すれば，マスクが一方に偏る．

そこで，層 $\ell$ が残す数を，**入出力の情報の流れから切り離した重みの大きさ**の分布から決める．著者はこれを経験的な発見として書く——"we found that the magnitude of the weights detached from the input/output information flow is a good indicator of the overall distribution that the pruned network should maintain layer-wise"．この見積もりは，層がどのモダリティを処理するかを考えに入れるほど正確になる，とも書く．モダリティ $m$（例：視覚・テキスト）を入力として処理するパラメタの集合を $\Theta^m$，層 $\ell$ のその部分を $\Theta^m_\ell$ として，層 $\ell$ の残す数を

$$
k^m_\ell = \sum_{\theta\in\Theta^m_\ell} \mathbb{1}\bigl(\theta \in \mathrm{top}_k(|\cdot|, \Theta^m)\bigr)
$$

とし（式 7．$\Theta^m$ の中で大きさの上位 $k$ に入る層 $\ell$ の重みの数），層の中では式 6 の重要度で上位 $k^m_\ell$ 個を残す（式 8）．

まとめると，**層・モダリティごとの残す数を決める量は重みの大きさ $|\theta|$**（モダリティの中での順位）であり，**層の中で重みを選ぶ量は式 6 の $S(l)\,|\theta_{lr}|\,S(r)$** である．式 7 の $\mathrm{top}_k$ の $k$ をモダリティのあいだでどう分けるか（モダリティごとに同じ割合か）は本文に書かれていない．XVLM では視覚・テキスト・融合の三つを分けて示す（Figure 4）が，BLIP の各層をどのモダリティに割り当てたかは書かれていない．

単一モダリティのモデルでは，分けるべきモダリティが無いので，層ごとの割合を大局の大きさの枝刈りからそのまま取る（付録 A.2 "the pruning ratios can be directly injected from global magnitude pruning"）．

### 削った後の学習（§5，付録 B）

削ったモデルは，**各下流タスクで元の論文と同じ設定で fine-tune し**，乱数種を変えた3回の平均を報告する（§5）．付録 B の Table 11 によれば，エポック数は BLIP で ITR 6・IC 5・VQA 10，XVLM で ITR 10・IC 5・VQA 10 である（AdamW．学習率 $10^{-5}$–$5\times10^{-5}$）．fine-tune のあいだマスクを固定するかは，明示の一文が見当たらない．削らないモデルも同じ設定で走らせ直している．

## 実験設定

| | |
| --- | --- |
| モデル（§5） | BLIP<sub>BASE</sub>（視覚エンコーダと，テキストの符号化と復号を兼ねる encoder-decoder の混合 MED．MED の符号化器と復号器は self-attention 以外の重みを共有し，マスクも共有させる．付録 B.1）と XVLM<sub>CLIP</sub>（視覚とテキストのエンコーダが並列に処理し，上に融合エンコーダを置く．重みの共有なし）．どちらも視覚エンコーダは 16×16 のパッチ |
| タスク | 画像とテキストの検索（COCO，R@1・R@5），キャプション生成（COCO Captions，BLEU@4・CIDEr．付録で METEOR・SPICE），VQA（VQA2.0 の test-dev．3129 の答えから選ぶ閉じた形） |
| 削る割合 | 全体で 63%・75%（§5）と 90%（§6.1）．自明な割合（50% 以下）を超え，essential sparsity（約 70%）の近くを試すために選んだ |
| 較正データ | CC3M と Visual Genome（VQA の学習と重なる画像と質問の組は除く）から，バッチ 32 を 3000 バッチ．事前学習の 4M 件の約 5% |
| 比較手法 | データを使わない OMP（一回の大きさの枝刈り）・LAMP，データを使う SNIP・ITERSNIP・CHITA・CHITA++．勾配の要る手法には各モデルの事前学習の損失を使う（BLIP は ITC + ITM + LM，XVLM は ITC + ITM + MLM．付録 B.1）．付録 A で TAMT（マスクの学習）と層ごとの ℓ2 正規化も比べる |
| 比べない手法 | UPop・EfficientVLM．タスク固有の知識を要し，**構造化枝刈りを対象とする**ので，公平な比較にならないとして比べない（付録 B の Remark） |

## 結果

### 削る割合 63%・75%，fine-tune 後（Table 1・2．3回の平均）

主な手法だけを抜き出す（標準偏差は省く）．

| BLIP | 割合 | TR@1 | IR@1 | VQA test-dev | BLEU@4 | CIDEr |
| --- | --- | --- | --- | --- | --- | --- |
| 削らないモデル | 0% | 80.72 | 62.99 | 76.31 | 39.10 | 131.14 |
| OMP | 63% | 75.39 | 58.71 | 73.59 | 37.36 | 124.86 |
| CHITA++ | 63% | 75.00 | 58.01 | 73.52 | 37.52 | 125.54 |
| MULTIFLOW | 63% | 76.31 | 59.02 | 73.74 | 37.74 | 125.40 |
| OMP | 75% | 63.37 | 48.28 | 69.41 | 34.92 | 113.77 |
| CHITA++ | 75% | 64.62 | 48.72 | 70.13 | 35.77 | 116.97 |
| MULTIFLOW | 75% | 65.73 | 49.85 | 70.09 | 35.73 | 116.31 |

| XVLM | 割合 | TR@1 | IR@1 | VQA test-dev | BLEU@4 | CIDEr |
| --- | --- | --- | --- | --- | --- | --- |
| 削らないモデル | 0% | 78.18 | 60.94 | 76.92 | 38.99 | 130.43 |
| OMP | 63% | 76.02 | 58.96 | 75.16 | 37.97 | 126.13 |
| CHITA++ | 63% | 76.59 | 59.31 | 75.82 | 37.71 | 125.44 |
| MULTIFLOW | 63% | 77.35 | 60.21 | 76.02 | 38.47 | 128.59 |
| OMP | 75% | 70.27 | 53.85 | 73.48 | 35.74 | 118.37 |
| CHITA++ | 75% | 70.33 | 54.32 | 74.00 | 36.07 | 119.48 |
| MULTIFLOW | 75% | 73.87 | 56.94 | 74.81 | 37.40 | 124.60 |

- **VQA の正解率の低下は小さい**：XVLM で 76.92 → 76.02（63%）→ 74.81（75%），BLIP で 76.31 → 73.74 → 70.09．
- **BLIP は XVLM より大きく落ちる．** ITR では BLIP で7手法のうち3つ（ITERSNIP・75% の LAMP・75% の CHITA）が無作為に削る基準と同じ程度になる（Table 1 の注）．著者はここから "given a fixed task, different VLMs expose different ”prunabilities”" と述べる（§5.1）．
- **2番目に良い手法は設定ごとに入れ替わる**（§5.1–5.3）．VQA の結果から，VLM だけでなくタスクによっても削れる度合いが違う，と著者は述べる（§5.3）．
- R@5 の低下はどの手法でも小さく，汎用の知識は多くの手法で保たれる，と著者は読む（§5.1）．

### 削る割合 90%（§6.1，Figure 3，付録 A）

- **BLIP はどの手法でも意味のある結果を出せない**——ITR は R@1 ≤ 1%，VQA と IC は無作為の基準とほぼ同じ（§6.1）．
- **XVLM では MULTIFLOW が残る**：ITR の R@1 は TR 46.87・IR 34.77（Table 3），IC は BLEU@4 30.8・CIDEr 94.3（付録 Table 4）．平均で2番目の CHITA++ を VQA の正解率で +6.93，BLEU@4 で +10.14，TR@1 で +24.88 上回る（§6.1．XVLM の値と明記した一文ではないが，XVLM を論じた直後に置かれ，90% の ITR は XVLM でしか測っていない．個々の値は Figure 3 にある）．
- **著者の仮説**：削り方も総パラメタ数も同じでも BLIP は XVLM より落ちる．著者は "We hypothesize that parameters integrating different modalities are a key aspect to preserve, and that the explicit disentanglement among vision, text, and fusion modalities within XVLM makes it less sensitive to parameter removal" と書く．仮説として述べられ，検証はされていない．
- **タスクの難しさの順**：XVLM で削らないモデルと MULTIFLOW の差は，ITR で TR@1 約 40%・IR@1 約 43%，VQA で約 12%，IC で BLEU@4 約 20% であり，著者はタスクを VQA < IC < ITR の順に難しいとする．ただし指標による感度の違いでもありうると著者自身が断る．（Table 3 の 90% の値と削らないモデルの値から計算すると，この割合は差を削らないモデルの値で割った相対の低下に当たる．計算はこちらで行った．）

### アブレーション（§6.2，Table 3・Figure 4，XVLM の ITR）

| | 63% TR@1／IR@1 | 75% | 90% |
| --- | --- | --- | --- |
| 無作為 | 21.48／14.89 | 12.18／8.63 | 2.92／1.93 |
| マスクを反転（重要度の低い重みを残す） | 7.15／5.16 | 1.91／0.88 | 0.43／0.20 |
| 割合の事前分布なし（式 6 の全体の上位 $k$） | 0.01／0.02 | 0.02／0.01 | 0.02／0.03 |
| モダリティを分けない（重みの大きさの分布．OMP と同じ配り方） | 76.66／59.96 | 72.50／55.75 | 35.55／25.00 |
| MULTIFLOW | 77.35／60.21 | 73.87／56.94 | 46.87／34.77 |

- **配り方を定めずに式 6 の上位 $k$ を残すと，無作為より悪くなる**——Figure 4 のとおり浅い層（例：視覚）か，モダリティまるごと（例：テキスト）を大きく削り，モデルが崩れる（§6.2）．
- **重みの大きさの分布で配ると崩れは避けられる**が，モダリティを分けるとさらに良く，差は 90% で大きい（TR@1 で +11，IR@1 で +9）．著者の結論は "(i) considering potential biases in activation patterns among layers and modalities is fundamental for VLM pruning and (ii) in high-sparsity regimes, a small shift in the layer-wise distribution can correspond to a large performance gap"．
- Figure 4 の層ごとの割合の値は図にしか無く，本文書は図から値を読み取っていない．
- **辺とノード**（付録 C.2，Table 8）：辺（重みの大きさ）だけ／ノードだけ／両方で，TR@1 が 63% で 76.97／56.76／77.35，90% で 14.37／10.47／46.87．辺だけのほうがノードだけより良いが，どちらを外しても大きく落ちる．

### そのほか

- **速さ**（付録 C.1，Table 7）：A100 1枚で，MULTIFLOW は BLIP 981 秒・XVLM 691 秒．SNIP の約3倍，CHITA++ の約41倍速い．
- **単一モダリティ**（付録 A.2）：DINO で事前学習した ViT-B/16 を CIFAR10・CIFAR100・Flowers102 へ移すと，OMP と TAMT を上回る．較正の画像を 128 枚に減らしても多くの場合で変わらない．
- 本論文に redundancy・over-parameterization の語は無い．モデルとタスクで削れる度合いが違うことについて原典が測ったのは，性能の差（§5–6.1）と，配り方による層・モダリティごとの割合の違い（Figure 4）である．

## 本研究との関わりと限界

研究文書 §8.6 は，言語側の32層すべてで，注意ヘッドと MLP の中間のニューロンを同じ割合で削り，層の数・隠れ次元 960・視覚側は保ち，削った後は1エポックの学習で回復させる設計である．そのまま使えること・こちらで決めねばならないこと・当てはまらないことは，この設計に照らして分ける．

### 著者が明記した限界（付録 D）

- **非構造化である．** "The entire benchmarking of the main paper, as well as multiflow, are designed and evaluated with unstructured sparsity." メモリは減らせるが，FLOPs や実行時間の削減には結びつきにくい，と著者は書く．
- **構造化への拡張は今後の方向．** 非構造化の研究は構造化の手法の出発点になってきたとして，結合の重要度を集めてニューロン単位の基準を作った Molchanov ら（[48]）と，同様の考えを言語の Transformer の attention head に当てた Michel ら（[46]）を挙げ，"since multiflow already integrates an explicit formulation of neuron-level importance, we believe extending it to structured sparsity is a promising direction for future research" と結ぶ．構造化に当てた実験は無い．

### 原典が扱っていない点

- **生成型で自己回帰の小型 VLM．** 対象は BLIP<sub>BASE</sub> と XVLM<sub>CLIP</sub> で，画像トークンを言語モデルの入力列に直接並べる decoder-only の VLM（SmolVLM の構成）は扱っていない．Broader impact は BLIP-2 などほかの構成への展開を今後に挙げる．
- **grouped-query attention．** 全文に grouped-query・KV head の語は無い．
- **一つの層が複数のモダリティのトークンを処理する場合．** 式 7 はモダリティを「層が入力として処理するもの」で分けるが，同じ層に画像とテキストのトークンが混ざって入るとき，活性のノルム $\lVert\mathbf{a}_l\rVert_2$ やモダリティの割り当てをどうするかは書かれていない．
- **全層で同じ割合を当てる比較．** 比べたのは，配り方なし（全体の上位 $k$），重みの大きさの分布（OMP），モダリティ別の大きさの分布である．層ごとに同じ割合を当てる場合は Table 3 に無い．
- **短い回復の学習．** fine-tune は 5–10 エポックで，1エポックで回復させる設定に当たる結果は無い．

### そのまま使えること

- **ニューロン単位の重要度の形**（式 4・5）．入力ノードは「活性のノルム × そのノードから出る重みの大きさの平均」，出力ノードは「入る信号の強さの平均」である．SmolVLM の MLP の中間のニューロン $j$ は，`gate_proj`・`up_proj`（2560×960）の出力ノードであり，`down_proj`（960×2560）の入力ノードでもあるので，式 4・5 はどちらの側からもそのニューロンに一つの値を与える．注意ヘッドの出力（64 次元）は `o_proj` の入力ノードに当たる．これはこちらの対応づけで，原典が試したことではない．
- **層ごとの割合の配り方を誤ると崩れる**（Table 3）——特に重要度を層をまたいで直接比べると，深さによる偏りで浅い層を削りすぎる．構造化でヘッドやニューロンを層をまたいで比べるなら，同じ危険がある．
- **較正データは少なくてよい場合がある**（付録 A.2，128 枚）．ただし単一モダリティの ViT での結果である．

### こちらで決めねばならないこと

研究文書 §8.6 は，残す部品を Michel らの重要度（[sixteen-heads.md](sixteen-heads.md)）で選ぶと決めた．次の項のうち，§8.6 の決定を書いていないものは，本論文の手法を採るなら決めることである．

- **ヘッドとニューロンの重要度をどう作るか．** 式 4・5 のどちらの側（入力ノードか出力ノードか）を使うか，両方を掛けるか，`gate_proj` と `up_proj` の二つの出力ノードをどう合わせるか．ヘッドは 64 次元をどう集めるか（和か平均か）．原典は手がかりとして Molchanov ら・Michel らを挙げるだけである．
- **grouped-query attention の単位と丸め．** 15 本のクエリヘッドが5本の KV ヘッドを3本ずつ共有する．クエリヘッド単位で削るか KV ヘッドごと削るか，残す割合 75／50／25／12.5% を 15 本にどう丸めるかは，こちらで決める（中間のニューロン 2560 は割り切れる）．研究文書 §8.6 は，クエリヘッドを単位とし，四捨五入して 11／8／4／2 本を残すと決めた．
- **層ごとに配るか．** 研究文書 §8.6 は全32層で同じ割合を当てる．本論文は配り方が性能を大きく左右することを示したが，同じ割合との比較は無い．言語側だけを削る本研究ではモダリティの区別が無くなり，原典の形を当てるなら付録 A.2 の単一モダリティの形（大局の大きさの枝刈りから割合を取る）になる．そうすると層ごとに割合が変わり，研究文書 §8.6 の設計とは別物になる．
- **較正データ．** 原典はタスクに依らないために CC3M と Visual Genome を使う．本研究の目的はタスクに依らないことではないので，この制約は無いが，何で較正するかはこちらで決める．

### 当てはまらないこと

- **TA-VLP の動機**（未知のタスクへの移しやすさを保つ）は本研究の問いと違う．本研究は GQA の一つのタスクで，冗長さを削った後に整合した位置へ頼る度合いが変わるかを問う．
- **モダリティを分ける配り方**（式 7）は，視覚側を削らない本研究では使いどころが無い．BLIP と XVLM の差についての著者の仮説（モダリティを統合するパラメタが大事で，分離した構造は削れに強い）も検証されておらず，本研究のモデルに当てはまるかは原典から言えない．
- 原典の数値は，モデル・削る単位・回復の学習がすべて違うので，本研究の限界の目安にならない．原典は「冗長さ」や，削った後に答えがどの部品に頼るかを論じていない．

---

**確認**：2026-12-12．arXiv の abs ページ（題・著者・版の履歴・Comments「CVPR 2024」），arXiv の PDF v1（16頁．本文8頁，参考文献，補遺 A–D）と HTML 版 v1 を取得した．PDF を pdftotext でテキスト化して本文と補遺を読み，二段組で崩れた箇所と式 1–8 は HTML 版の本文と数式（LaTeX の alttext）で確かめ，Table 2・3 と Figure 3・4 は 7頁・8頁を画像にして見た．本文書の数値・逐語引用・節番号は v1 に照らした（arXiv の版は v1 だけである）．SmolVLM の重みの形（`gate_proj`・`up_proj` 2560×960，`down_proj` 960×2560）は手元の SmolVLM-500M-Instruct の safetensors の見出しで確かめた．**読めていないもの**：CVPR の会議録版（頁番号を含む）は取得していない．公開コードは見ておらず，式 7 の $k$ をモダリティのあいだでどう分けるか，BLIP の層のモダリティの割り当て，削る対象の層の種類（埋め込みや正規化の重みを含むか）は確かめていない．Figure 3・4 の値は本文に書かれたものだけを照合し，図から読み取っていない．補遺の Table 9（METEOR・SPICE）と Table 10（CHITA の λ の探索）は数値を照合していない．
