# ECoFLaP: Efficient Coarse-to-Fine Layer-wise Pruning for Vision-Language Models

**著者**：Yi-Lin Sung，Jaehong Yoon，Mohit Bansal（ノースカロライナ大学チャペルヒル校）
**掲載**：ICLR 2024（PDF の頁頭 "Published as a conference paper at ICLR 2024"）．arXiv:2310.02998 v1 2023-10-04／v2 2024-01-26
**原文**：[arXiv](https://arxiv.org/abs/2310.02998)・[プロジェクトページ](https://ecoflap.github.io/)

**視覚言語モデルの重みを1回で削るとき，層ごとの削る割合を大局の重要度（ゼロ次近似の勾配）で先に決め，その割合のもとで層の中の重みを Wanda の局所の基準で選ぶと，全層に同じ割合を当てる層単位の手法より性能が保たれ，差は削る割合が高いほど開く．ただし削るのは個々の重み（非構造化）である．**

## 位置づけ

BLIP-2 のように視覚の部品と言語の部品を組み合わせた視覚言語モデルを，再学習なしに1回で削る（one-shot）枝刈りの手法である．層単位の枝刈り（SparseGPT，Wanda）は層の中の重要度だけで削るので，全層に同じ割合を当てるほかなく，視覚と言語の部品で重みや勾配の分布が大きく違う（§3.2，Figure 1）ことに対処できない，というのが著者の出発点である．本論文はこれを，割合を決める段（Coarse）と重みを選ぶ段（Fine）に分けて解く．

研究文書 §8.6 は，残す注意ヘッドとニューロンの基準を選ぶために構造化枝刈りの原典を調べ，本論文はその中で読んだ．**削る単位は個々の重みであり，ヘッドやニューロンではない**．研究文書 §8.6 が本論文の観察を挙げるのは，全層で同じ割合に削る設計の代償を述べるところである．本研究に関わるのは主に，層（ブロック）ごとの削る割合の配り方と，視覚側と言語側で削れる度合いが違うという観察である．

## 主張

1. **層単位の枝刈りは，大局の情報を欠くために最適でない圧縮になりがちである**——要旨の言葉では "they often suffer from suboptimal model compression due to their lack of a global perspective"．
2. **層（ブロック）ごとの削る割合を大局の重要度で決め，そのうえで層単位の非構造化の枝刈りを行う二段の手法を提案する**——要旨："We first determine the sparsity ratios of different layers or blocks by leveraging the global importance score, which is efficiently computed based on the zeroth-order approximation of the global model gradients. Then, the model performs local layer-wise unstructured weight pruning based on globally-informed sparsity ratios."
3. **削る割合が高い領域で，既存の枝刈りより性能が大きく良い**——要旨："demonstrating significant performance improvements over prevalent pruning techniques in the high-sparsity regime"．
4. ゼロ次の勾配を使うと，1次の勾配で大局の重要度を見積もる比較手法より GPU メモリを最大 40% 減らせる（§1）．

## 手法

### 枠組み（§4.1，式 1–4）

対象は BLIP 系の構成で，視覚エンコーダ $f_v(\cdot;\mathbf{W}^v)$（$M$ 層），言語モデル $f_l(\cdot;\mathbf{W}^l)$（$N$ 層），両者をつなぐ Q-Former $f_q$ から成る（§3.1）．**視覚と言語のモデルを削り，Q-Former は削らない**——全体のパラメタの約 5% しかないからである（§4.1："we compress the vision and language model in BLIP variants while keeping Q-Former intact because it is sufficiently lightweight, occupying only ∼ 5% of the parameters in the whole framework"）．

層単位の枝刈りは，前の層までを削った後の入力のもとで，層 $i$ の局所の目的 $\mathcal{L}_i$ に照らした重要度 $\mathcal{S}$ で重みを選ぶ（式 1）：

$$
\widehat{\mathbf{W}}_i = \arg\max \mathcal{S}(\mathbf{W}_i \mid \widehat{\mathbf{W}}_{i-1}, \mathcal{D}, \mathcal{L}_i),\quad \text{s.t.}\ \frac{|\widehat{\mathbf{W}}_i|}{|\mathbf{W}_i|} = p_i
$$

ここで $p_i$ は層 $i$ の削る割合（sparsity）で，**層単位の手法では全層で同じ**である（"Basically, $p_i$ is the same for all layers in layer-wise pruning methods"）．

**Coarse の段：大局の重要度から層ごとの割合を決める．** 大局の損失 $\mathcal{L}$ で全体を一度に削れば層ごとの割合が得られるが（式 2），全重みの勾配と argmax が要って重い．そこで，重みの重要度 $\mathbf{s} = \mathcal{S}(\mathbf{W}\mid\mathcal{D},\mathcal{L})$ を求め，残す割合（1 − sparsity）を重要度に**線形に**比例させる（式 3・4）：

$$
\mathrm{normalize}(\mathbf{s}_i, \mathbf{s}) = \frac{\mathbf{s}_i}{\sum \mathbf{s}},\qquad
p_i = 1 - \frac{\mathrm{normalize}(\mathbf{s}_i,\mathbf{s}) \cdot N_{\mathrm{select}}}{|\mathbf{W}_i|},\quad N_{\mathrm{select}} = (1-p)\cdot|\mathbf{W}|
$$

$p$ は全体の目標の削る割合，$N_{\mathrm{select}}$ は残す重みの総数である．つまり層 $i$ が残す重みの数は，層 $i$ の重要度が全体に占める比に比例する．

- **層ごとの上限 $p_{\max}$．** 大局の枝刈りが一つの層の重みをすべて削ってしまう layer collapse（Tanaka ら）を避けるため，層ごとの削る割合に上限を置く．上限を満たす分の重みを各層で先に選び，その数を $N_{\mathrm{select}}$ から引いてから式 3 を当てる．実験では $p_{\max} = p + 0.1$ に固定する（§6.2，付録 C）．
- **ブロック単位の割合．** "we find using the same sparsity ratio for the layers in one block (such as the feed-forward layer and attention layer in a transformer block) makes the results more robust" とし，ブロック内の層の重要度を集めた group score からブロックごとの割合を決める形に広げている（§4.1）．**集め方（和か平均か）は本文に書かれていない．**

**Fine の段：層の中で重みを選ぶ．** 得た割合 $p_i$ を式 1 に戻し，**Wanda** の重要度で層の中の重みを削る（§4.1）．付録 C の Table 8 が各手法の重要度を並べている：

| 手法 | 大局か層単位か | 重要度 |
| --- | --- | --- |
| Global Magnitude Pruning | 大局 | $\lVert W\rVert_{ij}$ |
| Gradient-based Pruning | 大局 | $\lVert W\rVert_{ij}\cdot\lVert\nabla_{W_i}\mathcal{L}\rVert_{ij}$ |
| SparseGPT | 層単位 | $[\lVert W\rVert^2/\mathrm{diag}(XX^{\top}+\lambda I)^{-1}]_{ij}$ |
| Wanda | 層単位 | $\lVert W_{ij}\rVert\cdot\lVert X_j\rVert_2$ |
| ECoFLaP（Wanda とゼロ次） | 混合 | 第1段：$\lVert\nabla_{W_i}\mathcal{L}\rVert_{ij}$／第2段：$\lVert W_{ij}\rVert\cdot\lVert X_j\rVert_2$ |

（表は原文の記法のまま．Wanda の $X_j$ は入力の活性で，§5 は "the multiplication of the weight magnitude and the norm of input activation" と説明する．）付録 D は Fine の段を SparseGPT に替えた組み合わせも示す．

### 大局の重要度の二つの量（§4.2，式 5）

- **1次の勾配（ECoFLaP + First-order Gradient）．** 最初の試みとして $|\mathbf{W}|\cdot|\nabla_{\mathbf{W}}\mathcal{L}(\mathbf{W},\mathcal{D})|$（LeCun らの Optimal Brain Damage）を大局の重要度に使う．著者は，5B パラメタ未満の多くのモデルでは扱えるが，LLaMA 7B では float16・バッチ1でも 40GB を超えるとする．
- **ゼロ次の勾配（本論文の主たる形）．** 逆伝播を順伝播二回（forward-forward）に置き換え，層 $i$ の重みを同じガウス雑音 $z$ で正負に揺らした損失の差から見積もる：

$$
\left\lVert \nabla_{\mathbf{W}_i}\mathcal{L}(\mathbf{W}_i,\mathcal{D})\right\rVert_2 = \mathbb{E}_{d\sim\mathcal{D}}\!\left[\mathbb{E}_{z\sim N(0,1)}\!\left[\left|\frac{\mathcal{L}(\mathbf{W}_i+\epsilon z,d)-\mathcal{L}(\mathbf{W}_i-\epsilon z,d)}{2\epsilon}\right|\right]\right]
$$

この値を $\mathbf{W}_i$ の重要度とする——**層 $i$ に一つのスカラーである**（手順の (4) は "all terms are scalars" と書く）．**重みの大きさは掛けない**——"we do not multiply it with the weight magnitude as solely using the approximated gradients works better empirically"．雑音は1本で足りるとする（§4.2，Table 6）．

まとめると，**層ごとの割合を配る量**（Coarse）はゼロ次の版では層（ブロック）ごとのスカラー $\lVert\nabla_{\mathbf{W}_i}\mathcal{L}\rVert_2$ であり，**層の中で重みを選ぶ量**（Fine）は Wanda の $|W_{ij}|\cdot\lVert X_j\rVert_2$ である．1次の版で，重みごとの $|W|\cdot|\nabla\mathcal{L}|$ から $\mathbf{s}_i$ をどう作るか（層の中で和を取るか）は本文に明示されていない．大局の損失 $\mathcal{L}$ が BLIP-2 で何の損失かも本文に書かれていない（較正データは CC3M である．付録 C）．

### 削った後の学習

**主実験（BLIP-2，CLIP，FlanT5，EVA-ViT，LLaMA）は削った後に学習し直さず**，そのまま零ショットで評価する（§5 "We evaluate the zero-shot ability of BLIP-2 on various datasets after pruning"）．BLIP の NLVR2 と COCO Captions でだけ，削った後に fine-tune した結果を UPop と比べる（Table 3．"ECoFLaP finds an important subset of weights in the model in a single shot and then fine-tunes the pruned model"）．この fine-tune のエポック数・学習率などは本文にも付録にも書かれていない（付録 C は "We use NLVR2 and COCO captions as the calibration data for fine-tuning the BLIP backbone" とだけ書く）．

## 実験設定

| | |
| --- | --- |
| 主なモデル（§5） | BLIP-2：EVA-ViT（EVA-CLIP の ViT-g/14）と FlanT5 の構成．FlanT5 の大きさは本文に書かれていない |
| ほかのモデル | BLIP（ViT と BERT．NLVR2・COCO Captions で fine-tune 済みのもの），CLIP（型は本文に書かれていない），単一モダリティの EVA-ViT・FlanT5・LLaMA 7B |
| 評価（零ショット） | VQAv2（val）・OK-VQA（test）・GQA（test-dev）の正解率，NoCaps（val）の CIDEr・SPICE，Flickr30k（test）の TR@1・IR@1．CLIP は 11 の画像分類．FlanT5 は MMLU，LLaMA は WikiText（val）のパープレキシティ，EVA-ViT は ImageNet-1k（val） |
| 較正データ（付録 C） | 128 件．BLIP-2 は CC3M，EVA-ViT は ImageNet，FlanT5 と LLaMA は C4．Coarse の段のゼロ次の版は $|\mathcal{D}| = 32$，雑音1本，$\epsilon = 10^{-3}$（LLaMA だけ $10^{-1}$）．1次の版は $|\mathcal{D}| = 128$ |
| 比較手法（§5） | Global Magnitude Pruning，Gradient-based Pruning（1次の勾配×重みの大きさで3回に分けて削る大局の手法），SparseGPT，Wanda，UPop（削りながら再学習する VLM 向けの手法） |
| 乱数種（付録 C） | 各コードの既定：BLIP-2・FlanT5・EVA-ViT は 42，LLaMA は 0，CLIP は 1．乱数種を変えた繰り返しは書かれていない |

付録 E は GQA の評価を "out of 12578 questions" と書く．本研究の報告用データ（`testdev_balanced` 12,578 問）と問の数は同じだが，原典は分割を "test-dev" とだけ書き，balanced かは書いていない．

## 結果

### BLIP-2，削る割合 0.5，削った後の学習なし（Table 1）

| 手法 | メモリ（GB） | VQAv2 | OK-VQA | GQA | NoCaps CIDEr | SPICE | Flickr30k TR@1 | IR@1 | 平均 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 削らないモデル | – | 63.1 | 41.1 | 44.1 | 121.7 | 15.8 | 97.6 | 89.7 | 62.1 |
| Global Magnitude Pruning | 8.46 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.1 | 0.0 |
| Gradient-based Pruning | 22.4 | 56.9 | 35.3 | 41.7 | 96.8 | 13.5 | 93.0 | 82.4 | 55.4 |
| SparseGPT | 9.04 | 57.4 | 36.1 | 40.8 | 108.1 | 14.1 | 96.4 | 86.3 | 57.4 |
| Wanda | 8.87 | 57.9 | 35.3 | 42.2 | 106.9 | 14.1 | 95.1 | 84.6 | 57.2 |
| ECoFLaP（1次） | 22.4 | 59.4 | 36.3 | 42.3 | 109.9 | 14.2 | 95.9 | 86.2 | 58.2 |
| ECoFLaP（ゼロ次） | 8.93 | 58.4 | 35.6 | 42.9 | 110.2 | 14.3 | 95.5 | 85.8 | 58.0 |

- **GQA は 44.1 から 42.9 へ**（ゼロ次の ECoFLaP），Wanda では 42.2 へ下がる．
- Global Magnitude Pruning は 0.5 で意味のある出力を出せない．著者はその原因を視覚の部品に帰す——"we find that GMP suffers from pruning the vision module, EVA-ViT, so the degraded visual representation harms the multimodal model performance"（§6.1）．
- **削る割合を 0.6 に上げると Wanda との差が開き，VQA で 9.6% 上回る**（§6.1，Figure 4a．値は図にあり，本文はこの差だけを書く）．
- 削る割合 0.6 で Fine の段を SparseGPT にした組み合わせ（付録 D，Table 9）：平均 51.8（SparseGPT）→ 53.1，GQA 35.1 → 36.3．

### CLIP，削る割合 0.4（Table 2）

11 の分類の平均は，削らないモデル 65.3，Wanda 47.2，SparseGPT 58.7，ECoFLaP（Wanda と）56.0，ECoFLaP（SparseGPT と）61.0 である．**層単位の局所の重要度から層ごとの割合を作ると，全層に同じ割合を当てるより悪くなる**（Wanda の局所の重要度で 45.3，SparseGPT で 54.0）——"the strategy of using local scores leads to a decrease in performance compared to leveraging a uniform sparsity ratio"．著者はこれを，局所の重要度では層の重要さを測れないことの裏づけとする（Figure 1 の動機）．

### BLIP，削る割合 0.5，fine-tune の有無（Table 3）

| | NLVR2 val | NLVR2 test | COCO CIDEr | COCO SPICE |
| --- | --- | --- | --- | --- |
| 削らないモデル | 82.3 | 83.6 | 133.3 | 23.8 |
| fine-tune なし：Wanda | 78.3 | 78.1 | 97.1 | 18.4 |
| fine-tune なし：ECoFLaP | 79.1 | 79.2 | 111.0 | 20.3 |
| fine-tune あり：UPop | 80.3 | 81.1 | 128.9 | 23.3 |
| fine-tune あり：ECoFLaP | 81.8 | 82.5 | 132.3 | 23.8 |

（fine-tune なしの UPop は NLVR2 だけが 76.9／77.8 として載る．）

### 単一モダリティのモデル（§6.1，付録 B）

FlanT5（MMLU）と EVA-ViT（ImageNet）でも，削る割合を 0.1 から 0.6 へ上げると Wanda との差が開く（Figure 4b・4c．値は図にある）．著者の説明は "Since Wanda applies the same pruning ratio to all layers, performance degrades with increasing sparsity (∼ 40% ↑), which is catastrophic for some layers containing much more informative weights than others"．LLaMA 7B（削る割合 0.6，WikiText のパープレキシティ）：削らないモデル 7.26，Wanda 10.68，ECoFLaP 1次 10.16，ゼロ次 9.83（Table 7）．

### 割り当てた割合と，視覚・言語の差（§3.2，§6.2，Figure 1・6）

- **視覚と言語で重みの大きさと勾配の分布が大きく違う**（Figure 1a・1b．BLIP-2 の層の番号を横軸にし，視覚と言語の境に線を引く）．著者はこれを，層単位の手法が層をまたいで重要度を比べられない理由とする．Wanda では層ごとに入力の尺度が大きく違い，SparseGPT では層ごとの局所の損失が比べられない（Figure 1c）．
- **割り当てた割合は，視覚に低く言語に高い**——"our ECoFLaP variants allocate sparsity ratios in a similar distribution, in favor of lower sparsity ratios for the visual model and higher sparsity ratios for the language model"（§6.2，Figure 6，全体 0.5）．図からは，視覚側がおよそ 0.25–0.45，言語側がおよそ 0.5–0.6 に見える（図から読んだ概算で，本文に数値は無い）．著者はこれを，1次とゼロ次の勾配が似た割り当てを与える＝ゼロ次が安価な代わりになる証拠として示しており，視覚側が削りにくい理由は論じていない．
- 本論文に redundancy・over-parameterization の語は無い．視覚と言語で削れる度合いが違うことについて原典が測ったのは，重みと勾配の分布（Figure 1）と，割り当てた割合（Figure 6）と，Global Magnitude Pruning の失敗の原因の観察（§6.1）である．

### アブレーション（§6.2，BLIP-2，全体 0.5，VQA の正解率）

- **上限 $p_{\max}$**（Table 4）：0.5／0.6／0.8／1.0 で 57.9／58.4／57.1／51.6．上限を置かない（1.0）と layer collapse で落ちる，と著者は述べる．以後 $p_{\max} = p + 0.1$．
- **較正データの数**（Table 5）：16／32／64／128 件で 58.2／58.4／58.3／58.4．32 件を使う．
- **雑音の本数**（Table 6，順伝播の回数を揃えて）：1／4／8／32 本で 58.4／58.1／58.0／58.1．同じ予算なら雑音を増やすよりデータを増やすほうがよい．
- 付録 A は BLIP-2 の損失の地形が事前学習の重みのまわりで単一の滑らかな谷になると述べ（CC3M の 256 件，2500 回の摂動），ゼロ次の見積もりがうまくいく理由とする．

## 本研究との関わりと限界

研究文書 §8.6 は，言語側の32層すべてで，注意ヘッドと MLP の中間のニューロンを同じ割合で削り，層の数・隠れ次元 960・視覚側は保ち，削った後は1エポックの学習で回復させる設計である．そのまま使えること・こちらで決めねばならないこと・当てはまらないことは，この設計に照らして分ける．

### 原典が扱っていない点

- **構造化枝刈り．** 削るのは個々の重みである（要旨 "unstructured weight pruning"）．構造化枝刈りは関連研究で "aims to accelerate inference speed and throughput at the expense of model performance" と性格づけられるだけで（§2），本手法を注意ヘッドや MLP のニューロンの単位に当てる議論は無い．
- **grouped-query attention．** 全文に grouped-query・GQA attention・KV head の語は無い（GQA はデータセットとしてだけ現れる）．
- **生成型で自己回帰の小型 VLM．** 視覚言語の対象は BLIP-2（言語側は FlanT5），BLIP，CLIP である．自己回帰の decoder-only として扱うのは単一モダリティの LLaMA 7B（パープレキシティ）だけで，画像トークンを言語モデルの入力列に直接並べる構成（SmolVLM の構成）は扱っていない．
- **削った後の再学習の予算．** 主結果は再学習なしで，fine-tune した BLIP の設定（エポック数など）は書かれていない．1エポックで回復させる設定に当たる結果は無い．
- **乱数種による揺れ．** 各結果は1回の実行で，乱数種を変えた幅は報告されていない．

### そのまま使えること

- **層ごとに同じ割合で削ると，削る割合が高い領域で性能を損ねうる**，という観察（Figure 4，Table 1，Table 7）．ただし原典が比べたのは非構造化の重みの枝刈りである．研究文書 §8.6 は，全32層で同じ割合を当てる設計の代償として，この観察を挙げる——同じ割合で削ると，同じ割合を残しても，層ごとに配る場合より正解率が低くなりうる．これは原典の結果からの類推で，構造化枝刈りでの確認ではない．
- **局所の重要度から層ごとの割合を作ると，同じ割合より悪くなりうる**（Table 2，CLIP）．層をまたいで重要度を比べるなら，局所の量でなく大局の損失に結びついた量を使う，という指針．
- **層ごとの割合を配るなら上限を置く**（$p_{\max} = p + 0.1$，Table 4）．
- **モデルの大きさ．** 1次の勾配は 5B パラメタ未満の多くのモデルで扱えると著者は書く（§4.2）．SmolVLM-500M なら，ゼロ次の近似に頼らず1次の $|W|\cdot|\nabla\mathcal{L}|$ を使えるはずである（こちらの見立てで，原典が SmolVLM で確かめたことではない）．

### こちらで決めねばならないこと

研究文書 §8.6 は，残す部品を Michel らの重要度（[sixteen-heads.md](sixteen-heads.md)）で選ぶと決めた．次の項のうち，§8.6 の決定を書いていないものは，本論文の手法を採るなら決めることである．

- **重みの重要度をヘッドとニューロンの単位に集める方法．** Wanda の $|W_{ij}|\cdot\lVert X_j\rVert_2$ も1次の $|W|\cdot|\nabla\mathcal{L}|$ も重みごとの量である．ヘッド（SmolVLM の重みでは `q_proj`（960×960）の 64 行と `o_proj` の 64 列．`k_proj`・`v_proj` は 320×960 で，KV ヘッド5本分）や中間のニューロン（`gate_proj`・`up_proj` の1行と `down_proj` の1列）に集める方法（和か平均か，どの行列を入れるか）は原典に無い．
- **grouped-query attention での単位．** SmolVLM の言語側は 15 本のクエリヘッドが 5 本の KV ヘッドを3本ずつ共有する．クエリヘッドを1本ずつ削るのか，KV ヘッドとそれを共有する3本をまとめて削るのかは，こちらで決める．残す割合 75／50／25／12.5% は，中間のニューロン 2560 では 1920／1280／640／320 と割り切れるが，ヘッド 15 では 11.25／7.5／3.75／1.875 本となり，丸め方も決める必要がある．研究文書 §8.6 は，クエリヘッドを単位とし，四捨五入して 11／8／4／2 本を残すと決めた．
- **層ごとに配るか．** 研究文書 §8.6 は同じ割合を選んでいる．本論文の Coarse の段（層ごとのスカラーの重要度に比例して残す数を配る）は，配る量が層（ブロック）ごとのスカラーなので，残す数をヘッドやニューロンの数に読み替えれば当てられる形をしている（こちらの読み）が，原典はヘッド・ニューロンの単位でこれを試していない．
- **較正データと損失．** 原典は CC3M の 32 件（Coarse）・128 件（Fine）を使い，損失の種類を書いていない．本研究では GQA の学習データの一部と言語モデル損失を使うのが自然だが，それはこちらの決定になる．

### 当てはまらないこと

- **視覚側に低い割合が割り当てられたこと**（Figure 6）は，研究文書 §8.6 が視覚側を削らないとする理由（画像から取り出せる情報が減り，冗長さを削った効果と混ざる）とは別の観察である．原典は視覚側が大局の重要度で重いことを示したが，視覚側を削らない設計を検証したわけではない．
- 原典の数値（BLIP-2 の GQA 44.1 → 42.9 など）は，モデル・削る単位・再学習の有無がすべて違うので，本研究の限界の目安にはならない．
- 原典は「冗長さ」や「別の部品で答えを組み立てる余裕」を論じていない．削った後に答えがどの部品に頼るかも測っていない．

---

**確認**：2026-12-12．arXiv の abs ページ（題・著者・版の履歴・Comments「ICLR 2024」），arXiv の PDF v2（20頁．本文9頁，参考文献，付録 A–E と Algorithm 1）と HTML 版 v2 を取得した．PDF を pdftotext でテキスト化して本文と付録を通して読み，式 1–5 は HTML 版の数式（LaTeX の alttext）で確かめ，Figure 1・6 と Algorithm 1 は 4頁・17頁を画像にして見た．本文書の数値・逐語引用・節番号は v2 に照らした．v1 は読んでいない．**読めていないもの**：図の中の値（Figure 4 の曲線，Figure 6 の割合）は本文に書かれたものだけを照合し，Figure 6 の範囲は図から読んだ概算と明記した．公開コード（プロジェクトページから辿れるもの）は見ておらず，1次の版での $\mathbf{s}_i$ の作り方と group score の集め方は確かめていない．OpenReview のページは取得していない．SmolVLM の重みの名前と形（`q_proj` 960×960，`k_proj`・`v_proj` 320×960，`gate_proj`・`up_proj` 2560×960，`down_proj` 960×2560）は，手元の SmolVLM-500M-Instruct の safetensors の見出しで確かめた．
