# Are Sixteen Heads Really Better than One?

**著者**：Paul Michel（カーネギーメロン大学 Language Technologies Institute），Omer Levy（Facebook AI Research），Graham Neubig（カーネギーメロン大学 Language Technologies Institute）
**掲載**：Advances in Neural Information Processing Systems 32（NeurIPS 2019），2019．arXiv:1905.10650 v1 2019-05-25／v2 2019-07-01／v3 2019-11-04
**原文**：[arXiv](https://arxiv.org/abs/1905.10650)・[NeurIPS](https://papers.nips.cc/paper_files/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html)

**学習済みの Transformer の注意ヘッドの多くは，テスト時に1本ずつ除いても性能が有意には変わらず，層によっては1本に減らせる．マスク変数についての損失の勾配の絶対値の期待値でモデル全体のヘッドを並べ，再学習せずに刈ると，WMT で 20%，BERT で 40% までは目立った低下が無いが，それを越えると急に落ちる．**

## 位置づけ

注意ヘッドを除いたときの性能の変化から，ヘッドの要不要を調べた論文である．同時期の Voita ら（2019）も同じ観察をしており，本論文はそれを機械翻訳の外へ広げ，刈り込みと学習の経過の関係を加えたと述べる（§7）．重要度の指標 $I_h$ は，Molchanov ら（2017）の Taylor 展開による刈り込みと等価だと著者は書く（§4.1）．

既存ノートとの関係では，[hydra-effect.md](hydra-effect.md)・[self-repair.md](self-repair.md) が「除いても出力があまり変わらない部品も，他の部品に補われているだけかもしれない」と述べるのに対し，本論文はまさに除いても変わらないヘッドを「残りのモデルのもとで冗長」（"redundant given the rest of the model"，§3.2）と呼ぶ．どの部品が補っているかは測っていない．

研究文書 §8.6 は，残す注意ヘッドを選ぶ基準に本論文の重要度 $I_h$ を採り，MLP の中間のニューロンにも同じ形を当てる．

## 主張

1. **多くのヘッドは1本ずつ除いても性能が有意に変わらない**——"at test time, most heads are redundant given the rest of the model"（§3.2）．
2. **多くの層は1本のヘッドに減らせる**（§3.3）．ただし複数のヘッドを要する層もある（WMT の encoder-decoder attention の最終層）．
3. **モデル全体から刈ると，大きな部分は除けるが，大半のヘッドは残さねばならない**——"large parts of the network can be removed with little to no consequences, but that the majority of heads must remain to avoid catastrophic drops in performance"（§1）．刈ったぶん推論が速くなる（§4.3）．
4. **翻訳モデルでは encoder-decoder attention が self-attention よりはるかに多くのヘッドに頼る**（§5）．
5. **重要なヘッドとそうでないヘッドの差は，学習の早い段階で（ただし直後ではなく）決まる**（§6）．著者は予備的な証拠と位置づける（要旨："precursory evidence"）．

## 手法

### ヘッドを除く操作（§2.2–2.3，§3.2）

multi-head attention を，各ヘッドの出力の和として書く（式 1）：

$$
\mathrm{MHAtt}(x, q) = \sum_{h=1}^{N_h} \xi_h \,\mathrm{Att}_{W_k^h, W_q^h, W_v^h, W_o^h}(x, q)
$$

ここで $W_k^h, W_q^h, W_v^h \in \mathbb{R}^{d_h \times d}$，$W_o^h \in \mathbb{R}^{d \times d_h}$ はヘッド $h$ ごとの重みで，各ヘッドは自分の $W_o^h$ まで含む．この和の書き方は Vaswani らの「連結」の書き方と等価だと脚注2が断る．$\xi_h \in \{0, 1\}$ はマスク変数で，すべて 1 なら元のモデル，$\xi_h = 0$ でヘッド $h$ を除く．除くことは $\mathrm{Att}_h(x)$ を 0 に置き換えることである（§3.2）．$\mathrm{Att}_h(x)$ は入力 $x$ に対するヘッド $h$ の出力の略記である．

### ヘッドの重要度 $I_h$（§4.1）

マスク変数に対するモデルの感度の期待値を，重要度の代理の指標とする（式 2）：

$$
I_h = \mathbb{E}_{x \sim X} \left| \frac{\partial \mathcal{L}(x)}{\partial \xi_h} \right|
= \mathbb{E}_{x \sim X} \left| \mathrm{Att}_h(x)^{\top} \frac{\partial \mathcal{L}(x)}{\partial \mathrm{Att}_h(x)} \right|
$$

$X$ はデータ分布，$\mathcal{L}(x)$ は標本 $x$ での損失である．右の形は式 1 を式 2 に代入して連鎖律を当てたもの．

- **絶対値は標本ごとに取る．** 著者は "we find the absolute value to be crucial to avoid datapoints with highly negative or positive contributions from nullifying each other in the sum" と述べる．
- **計算は順伝播と逆伝播1回ずつ**で，学習より遅くない．
- **期待値を取るデータ**：本文は "In practice, we compute the expectation over the training data or a subset thereof" と書く．WMT では newstest2009–2012 のすべてを使った（脚注5）．BERT で使った部分集合は，本文に書かれていない．
- **層ごとの正規化**：Molchanov らの勧めに従い "we normalize the importance scores by layer (using the $\ell_2$ norm)" とある．式は書かれていない．一つの層の $I_h$ を並べたベクトルを，その $\ell_2$ ノルムで割るという読みが自然だが，それは本文の文からの読みである．
- **系列の位置の扱い**：$\mathrm{Att}_h(x)$ は系列全体の出力であり，内積が位置について和を取るのか，絶対値を位置ごとに取るのかは，本文に書かれていない．

### 刈り方（§4，§4.2）

モデル全体の注意ヘッドを $I_h$ で並べ，1本ずつ除く——"we sort all the attention heads in the model according to a proxy importance score ... and then remove the heads one by one"．層ごとに刈る割合を揃えるのではなく，**全層のヘッドを一つの順位で刈る**（"By jointly removing attention heads from the entire network, without restricting pruning to a single layer"，§1）．Figure 3 は，全ヘッド数の 10% ずつを $I_h$ の小さい順に除いたときの性能である．各段で $I_h$ を計算し直すかは，本文に書かれていない．

比較として，§3.2 の「1本だけ除いたときの性能の差」（oracle）で順を決めた場合も並べ，$I_h$ のほうが "faster and yields better results" だったとする．

**刈った後に再学習はしない．** 刈った後の性能はすべて刈ったままのモデルで測っている．§4.2 は，刈り込みを進めると性能が急に落ちることを "meaning that neither model can be reduced to a purely single-head attention model without retraining or incurring substantial losses to performance" と書くが，再学習を伴う実験は本文と付録に無い．

## 実験設定

| | |
| --- | --- |
| WMT（§3.1） | Vaswani らの "large" Transformer，6層・各層16ヘッド，WMT2014 英→仏で学習済み（Ott ら 2018 のモデル）．評価は newstest2013 の BLEU．注意は Enc-Enc・Enc-Dec・Dec-Dec の3種で，いずれも multi-head．有意性は paired bootstrap（1000回） |
| BERT（§3.1） | BERT base-uncased（12層・各層12ヘッド）を MultiNLI で微調整．評価は matched 検証集合の正解率．有意性は t 検定 |
| 別の領域での再現（§3.4） | BERT は MNLI mismatched，WMT は MTNT（英→仏） |
| 1本だけ残すヘッドを別集合で選ぶ（§3.3，付録 A） | WMT は newstest2013 で選び newstest2014 で評価．BERT は MNLI の学習集合から無作為に選んだ 5,000 件で選び，matched 検証集合で評価 |
| 速度（§4.3） | BERT の全ヘッドの 50% を実際に刈る．GeForce GTX 1080Ti の2台で各3回 |
| 学習の経過（§6） | WMT より小さい 6層・各層8ヘッドのモデル（IWSLT）を IWSLT 2014 独→英で学習し，各エポックで §4.2 と同じ刈り込みを行う |
| 追加の課題（付録 B） | 微調整した BERT で SST-2・CoLA・MRPC，§6 の IWSLT モデル |

## 結果

### 1本ずつ除く（§3.2，Table 1）

WMT の encoder self-attention の 96 本のうち，除くと有意（$p < 0.01$）に性能が変わるのは 8 本で，その半分は BLEU が**上がる**（元の BLEU は 36.05）．Table 1 の差は −0.53 から +0.24 の範囲にある．WMT・BERT の全ヘッドについて（Figure 1），本文は "the majority of attention heads can be removed without deviating too much from the original score" と述べ，除くと性能が上がるヘッドもあるとする．

### 1本だけ残す（§3.3，Table 2・3，付録 A）

各層で最も良い1本だけを残したときの差：

- **WMT（Table 2）**：Enc-Dec の第6層が **−13.56 BLEU**，第5層が −1.55，Enc-Enc の第1層が −1.31 で，それ以外の層は ±0.4 以内．
- **BERT（Table 3）**：12層すべてで −0.96% から +0.10% の範囲にあり，どれも $p < 0.01$ で有意でない．
- 残す1本を別の集合で選んでも（付録 A，Table 5・6），"keeping only one head does not result in a statistically significant change in performance for 50% (resp. 100%) of layers of WMT (resp. BERT)"．Table 5 では Enc-Dec の第6層が −18.89 BLEU である．

### 重要なヘッドは評価集合をまたいで似る（§3.4，Figure 2）

1本ずつ除いたときの効果は，領域の違う評価集合とのあいだで正の相関を持つ（Pearson の $r$ は WMT で 0.56，BERT で 0.68）．著者は，最も重要なヘッドが "universally" 重要であることを示唆すると述べる．

### 全層から刈る（§4.2，Figure 3，付録 B）

- $I_h$ の順に刈ると，"prune up to 20% and 40% of heads from WMT and BERT (respectively), without incurring any noticeable negative impact"．それを越えると性能は急に落ちる．
- 付録 B：SST-2 では 60%，CoLA・MRPC では 50% まで，目立った影響なく刈れる場合がある．
- 刈った割合ごとの値は Figure 3・6 の図にだけあり，本文に数値は無い．

### 効率（§4.3，Table 4）

1本のヘッドは注意層のパラメタの 6.25%（WMT），約 8.34%（BERT）を占め，両モデルともパラメタのおよそ3分の1が multi-head attention にある．全ヘッドの 50% を刈った BERT の推論は，バッチ 16・64 で **+17.5%** 速くなり，バッチ 1・4 では +1.9%・+2.7% にとどまる．

### 注意の種類による違い（§5，Figure 4）

Enc-Dec のヘッドを 60% を超えて刈ると性能が壊滅的に落ちるのに対し，Enc-Enc・Dec-Dec はヘッドの 20% だけでも BLEU 30 前後の翻訳を出す．

### 学習の経過（§6，Figure 5）

ごく早いエポック（特に1と2）では，性能は刈った割合に比例して下がり，ヘッドの重要さにほとんど差が無い．エポック10以降は，元の BLEU の 85–90% を保ったまま全ヘッドの 40% まで刈れる．著者は "the important heads are determined early (but not immediately) during the training process" とし，より原理的な調査は今後に残す．

### 冗長さについて

- 本論文の「冗長」は**除いたときの性能**で決まる——"If the performance sans h is significantly worse than the full model's, h is obviously important; if the performance is comparable, h is redundant given the rest of the model"（§3.2）．
- 測ったのは，ヘッドを除いた（0 に置き換えた）ときの BLEU と正解率だけである．ヘッドどうしの出力の似かたや，除いたヘッドの働きを他のどの部品が担うかは測っていない．
- 1本ずつなら大半が冗長でも，まとめて刈れば性能は崩れる（§1・§4.2）．著者は §4 の動機を "To test the compounding effect of pruning multiple heads from across the entire model" と書き，1本ずつ除いた結果だけでは複数を除いたときの効果が分からないことを踏まえている．

## 本研究との関わりと限界

研究文書 §8.6 は，SmolVLM-500M-Instruct の言語側の32層すべてで，注意ヘッドと MLP の中間のニューロンを同じ割合で削り，1エポックの学習で回復させる設計である．SmolVLM の言語側の値（32層，隠れ次元 960，注意ヘッド 15，KV ヘッド 5，head_dim 64，MLP の中間 2560，活性化 SiLU）は，手元のチェックポイントの `config.json` の値である．そのまま使えること・こちらで決めねばならないこと・当てはまらないことは，この設計に照らして分ける．

### 著者が明記した限界

- 1本ずつ除く実験と1本だけ残す実験の結果は "only valid on specific (and rather small) test sets" であり，他のデータへの一般化に疑いが残る（§3.4．このために別の領域の評価集合で同じ実験を行った）．
- 学習の経過についての二つの段階の解釈は，より原理的な調査を今後に残す（§6）．

### 原典が扱っていない点

- grouped-query attention，RMSNorm，SiLU のゲート付き MLP．
- 生成型の VLM と decoder だけの言語モデル（WMT の decoder self-attention はあるが，対象は encoder-decoder の翻訳と BERT である）．画像のトークン．
- MLP の中間のニューロンの刈り込み．
- 刈った後の再学習と，再学習で冗長さが戻るか．§6 は刈ったモデルの再学習ではなく，刈らずに学習したモデルを各エポックで刈ってみたものである．

### そのまま使えること

- **$I_h$ の式は，クエリヘッドごとに計算できる．** SmolVLM の注意層も，各クエリヘッドの出力（64 次元）を連結して出力の射影を掛ける形であり，本論文の脚注2のとおり，ヘッドごとの和に書き直せる．ヘッド $h$ の 64 次元の出力 $o_h$ に $\xi_h$ を掛けると考えても，出力の射影を通した 960 次元の寄与 $W_o^h o_h$ に掛けると考えても，$\partial \mathcal{L} / \partial \xi_h = (W_o^h o_h)^{\top} \partial \mathcal{L} / \partial (W_o^h o_h)$ は同じ値になる（こちらの導出）．
- **計算の手間．** 順伝播と逆伝播1回ずつで求まる．原典は期待値を学習データかその部分集合で取るので，部分集合で測れば1エポックの学習より軽い．
- **絶対値は標本ごとに取る**こと．

### こちらで決めねばならないこと

- **期待値を取るデータと損失．** 本論文は「学習データかその部分集合」としか書かず，$\mathcal{L}$ も「標本 $x$ での損失」としか定めない．本研究では，どのデータの何件で，どの損失で測るかを，こちらで決める．研究文書 §8.6 は，学習用の分割から引いた 1,024 問で，答えのトークンにだけ掛かる言語モデル損失を1問ごとに平均して測ると決めた．
- **系列の位置の扱い．** 位置について和を取ってから絶対値を取るか，位置ごとに絶対値を取るかは本論文に無い．SmolVLM では系列に画像のトークンも含まれるので，どの位置の出力を対象にするかも決めねばならない．研究文書 §8.6 は，画像と質問のトークンも含むすべての位置に一つの係数を置き，位置について符号のまま和を取ってから，問ごとに絶対値を取ると決めた．
- **層をまたぐか，層ごとに揃えるか．** 本論文はモデル全体を一つの順位で刈り，そのために層ごとに $\ell_2$ で正規化する．設計は各層で同じ割合を削るので，順位は層の中でしか使わない．層ごとの正規化は層の中の順位を変えない（層ごとに正の定数で割るだけである）ので，設計の削り方では意味を持たない．
- **grouped-query attention の扱い．** 本論文のヘッドは K・V を自分で持つ．SmolVLM では 15 のクエリヘッドが 5 つの KV ヘッドを3本ずつ共有する．クエリヘッドだけを除くなら $I_h$ はそのまま使えるが，KV の射影は減らない．KV ヘッドごと除くなら，3本の $I_h$ をどう一つの値にまとめるか（和か最大か）をこちらで決めることになる．本論文はこの場合を扱っていない．研究文書 §8.6 は，クエリヘッドを単位に削ると決めた．
- **割合の端数．** 残す割合 75／50／25／12.5% は，クエリヘッド 15 本では 11.25／7.5／3.75／1.875 本，KV ヘッド 5 つでは 3.75／2.5／1.25／0.625 つで，どちらも整数にならない．丸め方はこちらで決める．研究文書 §8.6 は，クエリヘッドを四捨五入して 11／8／4／2 本残すと決めた．
- **一度に刈るか，刻んで刈るか．** 本論文の図は 10% ずつ刈っているが，各段で $I_h$ を計算し直すかは書かれていない．設計は一度に刈って1エポック学習する．
- **MLP の中間のニューロン．** 本論文はヘッドしか刈らない．同じマスクの考え方を中間のニューロン $j$ に当てる（$\mathrm{SiLU}(g_j) \cdot u_j$ に $\xi_j$ を掛け，$I_j = \mathbb{E}\,|\partial \mathcal{L} / \partial \xi_j|$ とする）のはこちらの拡張であり，本論文の結果はその妥当性を示さない．本論文が言うのは，$I_h$ が Molchanov らの Taylor 展開の方法と等価だということだけである．

### 当てはまらないこと

- **刈れる割合の数値．** 20%・40% などは，再学習しない BERT（MNLI で微調整）と WMT の翻訳モデルの値である．設計は削った後に1エポック学習し直すので，本論文の数値から SmolVLM の限界は予測できない．
- **冗長さの意味．** 本論文の「冗長」は除いても性能が変わらないことであり，研究文書 §8.6 の言う冗長さ——答えに要る計算を，整合したベクトルを経ない別の部品でも担えること——を，部品のあいだで確かめたものではない．$I_h$ で低いヘッドを刈れば研究文書 §8.6 の意味の冗長さが減るかは，本論文からは言えない．

---

**確認**：2026-12-12．arXiv abs ページ（題・著者・版の履歴・Comments「NeurIPS 2019」），arXiv の PDF v3（13頁．本文 8頁，参考文献，付録 A・B），NeurIPS の書誌ページ（題・著者・巻）を取得した．v3 を pdftotext でテキスト化して本文と付録の全文を読み，式 2 と展開した式（絶対値の位置）は 6頁を画像にして確かめた．本文書の書誌・数値・逐語引用・節番号を一件ずつ照合した．**読めていないもの**：v1・v2 の全文．NeurIPS 版の PDF．図の中の値（Figure 1–6 の点や線）は本文と注に書かれたものだけを照合し，図から読み取ってはいない．公開コード（脚注1）は読んでいない——$\ell_2$ 正規化の式，$I_h$ の位置の扱い，各段での再計算の有無は本文に無く，コードでも確かめていない．
