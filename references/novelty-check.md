# 新規性の調べ——個別の要約を作っていない文献

本研究の主張のうち，どこまでが既に報告されているかを見るために集めた文献の控えである．二度に分けて集めた．一度目は，2026-10-11 の下書きを 2026-11-13 に公開ページで確かめ直して取り込んだ 21 本である．二度目は，2027-01-01 に，内部表現に手を加える研究を，範囲と検索語を決めて調べた分である．個別の要約がある論文は [README.md](README.md) の目録にあり，ここには要約を作っていないものを置く．

## 読むときの注意

- **読んだ深さは論文ごとに違う．** 各項の「読んだ範囲」に書いた．本文の全部を読んだものは少なく，多くは該当する節だけ，E 節は要旨が中心である．論文に書くときは，原典の本文に当たり直す．
- **「見当たらなかった」は，その項の読んだ範囲の中でのことである．** A1・A2・B 節に 2027-01-01 に加えた論文では，全文も語で検索して確かめた．「見つからなかった」は，[探索の範囲](#探索の範囲2027-01-01)に書いた探索でのことである．どちらも，無いことの証明ではない．
- **2027-01-01 の分は，四つの領分に分けて，エージェントに探させ，読ませた．** 書誌と逐語引用は，エージェントが arXiv の abs ページか公式の書誌ページと，保存した本文で照合した．結論を左右する論文は，該当箇所をもう一度読み直した（[確認](#確認)）．
- **2027-01-01 に探したのは，学習中に損失で表現を動かす研究と，学習済みのモデルの表現を後から書き換える研究の代表である**（範囲の定めは `.ledger/literature.md`）．読めることと使われることの食い違いを観察や事後の介入で示す研究（C 節）と，ヤコビアンにもとづく感度の測り方は，探し直していない．
- **研究文書（`docs/`）は，ここに挙げた文献を引いていない．** 読めることと使われることの区別の先行研究として研究文書が挙げるのは，Belinkov の総覧と Elazar らである（§2，§6）．

## 調べで分かったこと

### 既に報告されていること

| 主張 | 報告している文献 |
| --- | --- |
| 線形に読めることと，使われることは一致しない | Elazar ら（[amnesic-probing](amnesic-probing.md)），Ravichander ら（[probing-paradigm](probing-paradigm.md)），Belinkov の総覧（[probing-classifiers](probing-classifiers.md)）．VLM と視覚モデルについては C 節 |
| 学習に補助損失を足して性質を読み取りやすくしても，振る舞いはほぼ変わらず，その性質と出力の結びつきは弱い | Balogh & Jelasity（A1 節）．チェスの系列モデルの最終層に，盤面を当てるプローブの損失を足した．補助損失なしの群と比べている．標的を無作為にした群は見当たらなかった |
| VLM で，補助損失で教師した latent トークンを壊したり置き換えたりしても，正解率がほとんど変わらない | Zhang ら（[cosine-misleads](cosine-misleads.md)），Viveiros ら（[latent-bypass](latent-bypass.md)）．A2 節の Xin Zhang ら（2605.02735），Zhang・Bigverdi・Krishna，Rong Li ら（GeoReader），Guo ら，You Li ら（2602.22766）も同じ向きの結果を報告する．ただし，既存のモデルの一部では，ゼロや分布の外の雑音に替えると大きく下がる（A2 節の Zhang・Bigverdi・Krishna と You Li ら，[latent-bypass](latent-bypass.md) の表1） |
| 表現を補助損失で整合すると，線形の読み取りは上がるのに，課題の成績が下がる | Chen ら（A2 節）．ロボットの行動モデルの中間層で，LoRA では腕の状態，全体の微調整では，ずらした初期姿勢での位置と変位の読み取りについて．補助損失なしの群と比べている．Vompa ら（A2 節）も，最終層に掛ける損失の重みを大きくすると，線形分離は上がり，生成の正解率は下がると報告する |
| 補助損失なしの群，正しい標的の群，標的を並べ替えた群と回した群を比べ，損失が与えた性質は上がるのに，下流の正解率は一貫しては上がらない | Brady ら（A2 節）．手を加える対象は隠れ状態でなく attention である |
| 補助損失の効果が，標的を無作為にしても同じだけ出る | Shrestha ら（A2 節）．VQA-CPv2 の正解率で，入力の領域への感度を人の手がかりに合わせる損失について |
| 損失で足した性質や表現に，出力が頼るようになる（本研究の結果と逆向き） | 介入で示した例に，Ye & Cui（旗の上書き），Liao ら（2607.03728．チャネルの入れ替え），Ji ら（学習した後の活性を，元のモデルへ移す）が在る．Jiang らは，表現を別の入力へ注入したときの性能が上がると示したが，通常の順伝播で答えがその層に頼る度合いの測定は見当たらなかった．Todd らと Yuchi らは，課題の成績が上がると報告するが，Todd らは教師した部分空間の移植では成績が再現しないとし，Yuchi らは利用を介入で測っていない（A1 節，B 節） |
| 中間層に中間の答えを教える補助損失を足しても，課題の正解率が上がらない | Balesni ら（A1 節）．Llama 3 8B の第10ブロックに，二段の質問の橋渡しの実体を教えた．補助損失の値は，評価の問いでは偶然に近いままで，読み取りが上がった例ではない |
| 中間変数を分類器で読めるよう表現ごと学習させた比較群（原典の呼び名で MULTI）は，分布シフト下の振る舞いの正解率が，構造についての学習目的を持たない群（STANDARD）と同じく 0.00% だった | Geiger ら 2022 の MNIST-PVR（[interchange-intervention](interchange-intervention.md) の表1．入れ替え介入の test は MULTI 20.50%，STANDARD 20.60%，interchange intervention training（IIT）の群 94.85%）．比較群の一結果で，論文の問いではない |
| タスクの種類をラベルにした対照損失を，答えの交差エントロピーに足して，言語モデルの中間層・末尾トークンの隠れ状態に掛ける | Jiang ら（B 節）．GPT-2 の第7層で，ラベルは in-context learning の 5 種のタスクの同一性である |
| GQA の program を，VQA モデルの表現への補助教師にする | Kervadec ら 2021（[program-supervision](program-supervision.md)）．program 全体（演算・引数・依存）を予測させる損失で，表現が答えに使われるかを確かめる介入は全文に見当たらなかった．学習時に正解の program を別の質問のものに差し替えた対照は在り，正解率は補助損失なしの群より低い（要約の「無作為 program の対照」） |
| 解き方の構造が一致するか近い問題を，表現の上で近づける損失の正例や対にする | Li ら 2022（[pattern-contrast](pattern-contrast.md)）．算数文章題の式の木構造で，三つ組の損失．B 節の Shen ら（式の一致），Mingyue Liu ら（論理の規則の型），Małkiński & Mańdziuk（抽象規則）は対照損失の正例に，Liang ら（解の木の上位の演算子の一致）は対か否かを当てる二値の損失の対に，Yiyao Li ら（式の木の距離）は三つ組の損失の正例にする．VQA では Whitehead ら（B 節）が，同じ技能を要する質問を，質問文の近さで選んで近づける |

### この探索で前例が見つからなかったこと

1. **program の演算子列（署名）を supervised contrastive loss のラベルにし，VLM の中間層の表現に掛けること**（研究文書 §3）．言語モデルでは Jiang らが，タスクの種類をラベルにして中間層に掛けている．VQA では Whitehead らが，同じ技能の質問を近づける対照損失を出力の側に掛けている．Whitehead らは，同じ推論の手順を要する質問に注釈を付けて使う方法を "A straightforward approach" と呼び，その注釈は合成データ（GQA と CLEVR を引く）では得られると書いたうえで，実画像のデータには無いとして，質問文の近さで代えている．
2. **補助損失で読み取りやすさが上がるのに，その層への依存が下がることを，補助損失なしの群とラベルを並べ替えた群の両方と比べて示すこと**（研究文書 §5.1，§5.3）．要るのは三つである．隠れ状態に足した性質の読み取りが上がること．その表現の利用を介入か感度で測り，伴わないか下がると示すこと．補助損失なしの群と，標的やラベルを無作為にした群の両方と比べること．このうち二つまでを持つ研究は在る（「近い研究が，どの要素を持つか」の表）．三つに最も近いのは Todd らである．教師した構造が表現に強まり，その部分空間を元のモデルへ移しても正解率はほぼ変わらず，値を並べ替えた群も在る．ただし，並べ替えた群については正解率のほかの測定が見当たらず，依存が下がるという報告でもなく，正解率は大きく上がる．補助損失を掛けた層・位置への依存が補助損失なしの群より下がると，介入か感度で示した報告は，この探索では見つからなかった．Chen らは，整合を掛けた視覚トークンへ行動の expert が向ける attention の割合が，補助損失なしの群より下がると報告するが，この割合では制御の回復を診断できないとしている（A2 節）．

**探し直していないこと．** VLM で，ヤコビアンにもとづく感度で層への依存を測ることは，前例が見つからなかったという 2026-10-11 の下書きの探索の報告のままである．下書きの探索は範囲と検索語の記録が無く，2027-01-01 には探し直していない．Jacobian lens を使う研究は，下書きの探索ではテキストの言語モデルと反復型の構造のものだけが見つかった（C 節の末尾の 2 本）．

### 近い研究が，どの要素を持つか

「利用の測り方」は，足した性質や表現が出力に使われるかを，介入か感度で測ったかである．課題の成績だけを測ったものは，成績と書いた．

| 研究 | 損失を掛ける所 | 補助損失なしの群 | 標的やラベルを無作為にした群 | 足した性質の読み取り・整合 | 利用の測り方と結果 |
| --- | --- | --- | --- | --- | --- |
| 本研究 | VLM の中間層・プロンプト末尾の隠れ状態．射影なし | 在る | 在る（バッチの中での並べ替え） | 上がる | 感度．依存は下がり，並べ替えの群では下がらない |
| Balogh & Jelasity | 系列モデルの最終層 | 在る | 見当たらない | 上がる | 勾配の向きなど．結びつきは弱い．合法手の割合はほぼ変わらない |
| Chen ら | 行動モデルの第12層の視覚トークン．射影あり | 在る | 未学習の教師の群が，全体の微調整にだけ在る | LoRA で腕の状態は上がり，グリッパの状態は下がる．全体の微調整で，腕の状態は下がり，ずらした初期姿勢での位置と変位は良くなる | 成績と attention の割合だけ．どちらも下がる |
| Brady ら | attention（全層・全ヘッドの平均） | 在る | 在る（別の画像のマスク，回転） | 上がる | 成績と相関だけ．一貫した向上は無い |
| Liao ら（v2，§7.1） | 出力から計算した量 | 在る | 在る（無作為な線形結合） | どの群もほぼ上限 | チャネルの入れ替え．意味のある量でだけ上がる |
| Todd ら | 言語モデルの第18層・最終トークンの部分空間．出力の損失は足さない | 元のモデルと，出力の損失だけの群 | 在る（値の並べ替え，無作為な部分空間） | 元のモデルより上がる（図10） | 教師した部分空間の移植．正解率は上がるが，この移植では再現しない |
| Xin Zhang ら（2605.02735） | latent トークン | 見当たらない | 見当たらない | 整合は進む | ゼロ化・雑音・交換．ほぼ動かない．元のモデルへの移植では，正解率が上がる |
| Zhang・Bigverdi・Krishna | 深度のトークンの位置の隠れ状態．射影あり | 在る | 見当たらない | 見当たらない | トークンの置き換え．連続のトークンではほぼ動かない |
| Shrestha ら | 入力の領域への感度 | 在る | 在る | 感度は人の手がかりに近づく．HINT では，無作為な手がかりで学習しても近づく | 感度は，損失が直に合わせた量である．正解率は，無作為な手がかりでも同じだけ上がる |
| Ji ら | 行動モデルの 3 層の視覚トークン．head は推論時に捨てる | 元のモデル（追加の観測の有無も同時に変わる） | 見当たらない | 指示に応じて変わる成分が大きくなる | 活性の移植．元のモデルとの行動の差の大半が戻る |
| Ye & Cui | 全層の決めた 16 次元 | 元のモデルだけ | 見当たらない | 旗に現れる | 上書き．頼るようになる |
| Jiang ら | 言語モデルの第7層・末尾トークン | 在る | 見当たらない | タスクごとのまとまりが強まる | 別の入力への注入．性能が上がる |
| Zhang ら（cosine-misleads） | 挿入した latent トークン．視覚標的への回帰 | 見当たらない | 見当たらない | 整合度は損失の変種で違い，正解率と負に相関する | latent を壊す．正解率は約 4 ポイント以内しか動かない |
| Kervadec ら | 分類 head の直前の表現．program を予測させる | 在る | 在る（別の質問の program） | program の予測の質で示す | 介入は見当たらない．正解率は上がり，無作為では補助損失なしの群より低い |
| Yuchi ら | 言語モデルの深さ 90% の 1 層 | 在る | 見当たらない | 微調整の後の値は見当たらない | 成績だけ．平均では上がる |

Zhang ら（cosine-misleads）と Kervadec らの行は，それぞれの要約による．最も近い Zhang ら（cosine-misleads）と本研究の違いは，要約の「射程の外」に原文に照らして書いてある．要点は四つである．対象が挿入した latent トークンであること．補助損失が視覚標的への回帰（MSE）であること．補助損失を最初から掛けない群が見当たらないこと．学習時の標的やラベルを無作為にした群が見当たらないこと．

## 探索の範囲（2027-01-01）

四つの領分に分けて探した．検索語の原文と件数は[探索の記録](#探索の記録2027-01-01)にある．

| 領分 | 何を探したか | 読んだ深さ | 置いた節 |
| --- | --- | --- | --- |
| VLM・視覚・行動モデル | 学習中に損失で内部表現を動かす研究（表現の整合，latent への教師，隠れ状態への対照損失・正則化） | 近い順に本文．残りは要旨 | A2，E1 |
| 言語モデルと一般のニューラルネット | 損失で表現に性質を足した（または消した）うえで，その性質が出力に使われるかを問うた研究 | 同上 | A1，D，E2 |
| 解き方の構造 | program，演算子の列，式や推論の型，タスクの種類を，損失のラベルや教師にする研究 | 同上 | B，E3 |
| 後からの書き換え | 学習済みのモデルの表現を，重みを学習し直さずに動かす研究．系統ごとの代表に絞った | 書誌と中心の主張 | F |

この探索の限界は，次のとおりである．

- **検索は，題と要旨に出る語にしか届かない．** 補助損失の実験が論文の主題でないもの（Balogh & Jelasity がそうである）は，語を変えた WebSearch でたまたま拾えただけで，同じ種類の前例が本文の中に残っている見込みがある．
- **使えなかった道具がある．** arXiv API と Semantic Scholar の語の検索は，回数の制限で多くが失敗した．代わりに，arXiv の検索ページ，Semantic Scholar の被引用と一括検索，OpenAlex を使った．Google Scholar と OpenReview は使っていない．
- **被引用は，件数の多い論文では題と要旨を語で絞って見た．** 絞った語を持たない論文は見ていない．
- **手薄な所がある．** concept bottleneck と漏れ，latent adversarial training，表現の向きを変える安全性の学習は，題と要旨を見た程度である．ロボットの行動モデルは，題を語で絞って見ただけである．テキストの latent の推論，コードの言語モデル，text-to-SQL は，ほとんど当たっていない．
- **後からの書き換えは，網羅していない．** 代表の選び方は F 節に書いた．

## A．損失で足した表現や性質が，使われるか

### A1．言語モデルと一般のニューラルネット

| 書誌 | 確かめた内容 | 読んだ範囲 |
| --- | --- | --- |
| András Balogh，Márk Jelasity. "Verification of the Implicit World Model in a Generative Model via Adversarial Sequences." arXiv:2602.05903 v1（2026-02-05）．abs の Comments に ICLR 2026 に採択とある | チェスの棋譜で一から学習する GPT-2 型の系列モデルに，盤面を当てる線形プローブの損失を，次トークンの損失と並べて足す（"perform joint training by minimizing the combined loss of the next-token predictor head and the board state probe"，§4.2）．掛けるのは最終層の表現である．補助損失なしの群と比べ，駒のあるマスの読み取り精度は上がるが（表10），合法手の割合はほぼ変わらない（"a negligible effect on the soundness of the implicit world model"，§5.2）．最終層の表現についての二つの損失の勾配は，補助損失の有無によらず "almost orthogonal" である（§6，表2）．要旨は "the extracted board states have no causal role in next token prediction in most of the models" と書く．盤面の標的を無作為にした群と，活性への介入は見当たらなかった．読み取り精度の比較は，プローブの学習量が群のあいだで揃っていない（§4.3，付録 C） | abs，PDF v1 の §2.3，§3.1〜§3.2，§4.2〜§6，§9，付録 B〜D・E.5 |
| Chih-Ting Liao，Zhikai Pan，Qinglong Zheng，Huqin Weng，Chunlei Meng，Xin Cao. "What Drives the Prediction? How Neural Models Rely on Physical Information." arXiv:2607.03728 v2（2026-12-28）．abs の Comments に ICLR 2027 に採択とある．v1（2026-07-04）は Chih-Ting Liao，Xin Cao の "The Objective Decides: When a Learned Dynamics Model Uses a Conserved Quantity" で，題・著者・主張が違う | v2：事前学習済みの流体の予測モデルを，場の二乗誤差だけ，それに運動エネルギーの補助損失を足したもの，場の値の無作為な線形結合の補助損失を足したもの，の三つで微調整する（§7.1）．この補助損失は出力から計算した量に掛かり，隠れ状態には掛からない．運動エネルギーの線形の読み取りは，どの目的でも高い（"linear probes recover KE with R2 = 0.993–0.998 across objectives"）．エンコーダのチャネルを別の流れの値に入れ替えたときの選択性は，運動エネルギーの補助損失で上がり，無作為な線形結合では上がらない（"KE supervision raises selectivity by 0.053–0.157 over MSE alone, whereas RF changes it by −0.013 to +0.023"，§7.1．KE は運動エネルギー，RF は無作為な線形結合，MSE は二乗誤差だけの群を指す）．付録 A.1 の小さな系では，隠れ状態から線形の head でエネルギーを当てる補助損失も試しているが（表11），その結果の値は見当たらなかった．v1：凍結したモデルで，保存量は線形に読めるのに（振り子で R²=1.00），読み出した向きを別の状態の値で上書きしても，次状態の予測はほぼ変わらない（出力の変化と保存量の差の相関 τ が −0.01）．保存量を出す読み出しでは効く（τ が +0.97，表2）．v1 のこの反転の主張は，v2 の要旨と §1〜§8 に見当たらなかった | abs，PDF v2 の §1〜§8・付録 A・付録 C の一部，PDF v1 の §1〜§5・付録 B〜D の一部 |
| Eric Todd，Tal Haklay，Nikhil Prakash，Matthew Finlayson，Michael Hanna，Fenil R. Doshi，Daniel Wurgaft，Thomas McGrath，Owen Lewis，David Bau，Jack Merullo，Ekdeep Singh Lubana，Matthew Kowal，Thomas Fel，Atticus Geiger. "Neural Geometry as a Learning Signal." arXiv:2611.26832 v1（2026-11-19） | Llama-3.1-8B の LoRA の微調整で，残差ストリームの部分空間へ射影した活性について，変数の値ごとの重心を円やらせんの配置へ寄せる損失を掛ける（月の計算の課題では第18層・最終トークン）．出力の損失は足さない（"despite never training with a loss on model outputs"，§3.2）．正解率は 36.3% から 73.3% に上がり，出力の損失だけで学習した LoRA（71.9%）と並ぶ．値と重心の対応を無作為に並べ替えると 10.2% に，無作為な部分空間を教師すると 28.4% に下がる（付録 A.3.2）．教師した部分空間の活性だけを元のモデルへ移しても "it has almost no effect on the base model's accuracy (going from 36.3% to 37.3%)"（§3.3）で，著者は "beneficial off-target effects of fine-tuning that are not directly captured by the representations we supervise" とする．二つのモデルの活性の差が最も大きい 16 方向を移すと，改善の大半が戻る（§3.3）．出力の損失と併せて掛けた群は見当たらなかった | abs，PDF v1 の §1〜§6 の一部，付録 A.3〜A.4，B.3〜B.6 の一部 |
| Charles Ye，Jasmine Cui. "Efficient Representations are Controllable Representations." arXiv:2602.07828 v1（2026-02-08） | Phi-3-Mini の全パラメタの微調整で，残差ストリームの 16 次元を 5 つの概念の旗に割り当て，旗の値を標的へ寄せる二乗誤差を，交差エントロピーに足す．全層の，応答の側のトークンに掛ける．学習の第1段では，正しい旗の値を直に差し込む（§2）．推論時に旗を上書きすると生成が変わり（§3.2，例示），残りの次元からの概念の読み取り精度は，平均で 82.3% から 71.9% に下がる（表1）．"The model doesn't just tolerate the installed structure; it depends on it"（§1）．補助損失なしで同じデータを学習した群と，旗のラベルを無作為にした群は見当たらなかった | abs，PDF v1 の §1〜§7，付録 A・B |
| Bokai Ji，Jiapeng Chen，Yi Zhang，Zeyuan Ding，Yong Dai，Xiaozhu Ju，Jian Tang，Lemao Liu，Dejing Dou，Yong Liu. "Beyond Linear Decodability: Understanding and Improving Instruction Following in World Action Models." arXiv:2611.27401 v2（2026-12-10） | 動画生成を土台にしたロボットの行動モデルで，指示された物体がどのパッチに在るかを線形の head で当てる損失を，flow matching の損失に足す（§3.3）．3 層の視覚トークンに掛け，head は推論時に捨てる．指示に従う課題の成功率は 5.1% から 65.1% に上がる（§3.3）．補助損失で学習したモデルの，先頭のフレームの第8ブロックの出力を，元のモデルへ移すと，最初に実行する一連の行動で測った二つのモデルの差の，98%（学習に使った場面）と 88%（使っていない場面）が戻る（付録 G.5）．移したのは，足した性質の成分だけでなく，先頭のフレームの出力の全体である．補助損失は，指示だけを替えた追加の観測に掛かるので，補助損失の有無とデータの有無が同時に変わる．標的を無作為にした群は見当たらなかった（語の検索による） | abs，PDF v2 の §1〜§4.3，付録 G の一部 |
| Fengting Yuchi，Li Du，Jason Eisner. "LLMs Know More About Numbers than They Can Say." arXiv:2602.07812 v2（2026-02-17）．abs の Comments に EACL 2026（Oral）とある | 7B〜8B の言語モデル 7 種の LoRA の微調整で，二つの数の大小を当てる線形プローブの分類の損失を，言語モデルの損失に足す．掛けるのは 1 層で，深さ 90% の層を検証データで選んだ（付録 E）．補助損失なしの微調整と比べ，言葉での正答率は平均で 91.61% から 94.83% に上がる（表2）．活性への介入はしておらず，微調整の後のプローブの精度と，ラベルを無作為にした群は見当たらなかった | abs，PDF の §1，§2，§3.4〜§4，付録 E |
| Andrii Zahorodnii. "Improving World Models using Deep Supervision with Linear Probes." arXiv:2504.03861 v1（2025-04-04）．abs の Comments に ICLR 2025 Workshop on World Models とある | 次の観測を予測する LSTM の隠れ状態に，真の世界の変数を線形に読む二乗誤差を足す．足さない群と比べ，予測の損失が下がり，読み取りやすさが上がる（§3.1，§3.2）．標的を無作為にした群と，変数が予測に使われるかを問う介入は見当たらなかった | abs，PDF v1 の §1〜§4 |
| Mikita Balesni，Tomek Korbak，Owain Evans. "Lessons from Studying Two-Hop Latent Reasoning." arXiv:2411.16353（読んだのは v3，2025-09-06．最新は v4，2025-11-23） | Llama 3 8B Instruct の微調整で，二段の質問の橋渡しの実体を活性の上で解くよう促す補助損失を，言語モデルの損失に足す．掛けるのは，全 32 ブロックのうち第10ブロックの出力の，1 つのトークン位置である（"We apply the auxiliary objective to the output of a single transformer block at a single token position during fine-tuning"）．二通りの補助損失のどちらも "do not boost two-hop no-CoT accuracy" である．著者は，この損失が "do not incentivize the model to use the bridge entity as a query for another memory lookup" と書く．補助損失の値は，学習では 0 に達するが，評価の問いでは偶然に近く，ほかの実体には汎化しない（§3.2，図5）．標的を無作為にした群は見当たらなかった | abs，PDF v3 の補助損失の設定と結果の段落，議論の "The strength of activation-level supervision" の段落 |
| Anita Mahinpei，Justin Clark，Isaac Lage，Finale Doshi-Velez，Weiwei Pan. "Promises and Pitfalls of Black-Box Concept Learning Models." arXiv:2106.13314 v1（2021-06-24） | 概念表現が soft な場合，学習された概念表現は定義した概念以外の情報を符号化し，下流の分類器はその情報を予測に使う．joint でない学習でも漏れは起こり，自然な緩和策でも防ぎきれない（要旨 "concept representations learned by these models encode information beyond the pre-defined concepts"，"natural mitigation strategies do not fully work"） | abs，PDF v1 の §1・§3 |
| Marton Havasi，Sonali Parbhoo，Finale Doshi-Velez. "Addressing Leakage in Concept Bottleneck Models." Advances in NeurIPS 35（NeurIPS 2022），pp. 23386–23397 | soft な概念確率を使い，sequential または joint で学習した concept bottleneck model（CBM）では，概念確率を通じて情報が漏れ，概念への介入も損なわれる（本文 "Leakage occurs in soft CBMs when trained sequentially or jointly"）．この文は Mahinpei らを引いた背景の文で，この論文自身の新しい結果ではない | 書誌ページ，PDF の要旨と「Leakage」の段落 |

### A2．VLM・視覚モデル・行動モデル

| 書誌 | 確かめた内容 | 読んだ範囲 |
| --- | --- | --- |
| Qihang Chen，Tengjie Li，Hongwei Lu，Shikui Tu. "Knowing Is Not Acting: When Better Representations Fail to Improve Robot Control." arXiv:2612.26909 v1（2026-12-16） | ロボットの行動モデル π0.5 の学習で，第12層の視覚トークンを，射影 head を通して，凍結した教師の特徴へ cosine 距離で合わせる補助損失を足す（式2，式3）．補助損失なしの群は，学習するパラメタと行動の目的を揃えてある（§III-A）．LoRA では，腕の状態の線形プローブの R² が 0.6983 から 0.7265 に上がり，初期姿勢をずらした課題の成功率は 72.04% から 62.37% に下がる．同じ条件で，グリッパの状態の R² は 0.8185 から 0.7124 に下がる（表I）．全体の微調整では，腕の R² は下がるが，ずらした初期姿勢での位置の誤差は 7.54 cm から 5.78 cm に，変位の誤差は 8.08 cm から 5.19 cm に減り，成功率は 70.93% から 65.28% に下がる（表II）．未学習の教師を標的にした群は全体の微調整にだけ在り，そこでも成功率は下がる（表III）．整合した特徴への介入は見当たらず，原典も "resolving causal reliance requires targeted intervention on those internal features while holding downstream weights fixed"（§V-C）と書く．行動の expert の attention のうち，整合を掛けた前方カメラのトークンへ向く割合は，補助損失なしの群の 6.43% から 1.84% に下がるが（LoRA では 5.19% から 4.71%），著者は，この割合では制御の回復を確かには診断できないとする（§VII-B） | abs，PDF v1 の全文 |
| Alexander Brady，Tim Eilers，Junling Wang，Mubashara Akhtar. "Looking Is Not Grounding: Better-Localized Attention Does Not Ensure Grounded VLM Behavior." arXiv:2612.03353 v2（2026-12-18）．abs の Comments に NeurIPS 2026 の Workshop（VLM4RWD）で発表とある | LLaVA-1.5-7B の学習で，テキストから画像への attention（全層・全ヘッドの平均）を物体のマスクへ合わせる損失を，交差エントロピーに足す（§3.2，§3.3）．補助損失なしの群，正しいマスクの群，マスクを同じバッチの別の画像のものに替えた群，マスクを 180 度回した群を比べる（付録 E）．局在の指標は，正しいマスクでだけ大きく上がる（表8）．下流は "there is no detectable consistent improvement with attention supervision"（§5.2）である．ほかに測ったのは，局在と正誤の相関である（表6，表7）．出力が attention に頼る度合いへの介入・感度は見当たらなかった | abs，PDF v2 の §1〜§8，付録 A〜H |
| Xin Zhang，Qiqi Tao，Jiawei Du，Moyun Liu，Joey Tianyi Zhou. "Visual Latents Know More Than They Say: Unsilencing Latent Reasoning in MLLMs." arXiv:2605.02735 v2（2026-11-22）．abs の Comments に NeurIPS 2026 に採択とある | latent トークンを視覚の手がかりへ合わせる二乗誤差と，答えの損失を同時に最適化する既存の学習を調べる（式1）．"visual latents become progressively better aligned with task-relevant visual evidence, yet answer accuracy does not improve accordingly and often fluctuates"（§1）．こうして学習したモデルは，latent のゼロ化・雑音・別の例との交換に "nearly insensitive to all interventions (\|∆\| ≤ 1.00)" である（§4.2）．一方，学習の進んだ latent だけを元のモデルへ移すと，正解率が上がる（§3.1，図2）．補助損失だけを外して学習した群と，標的を無作為にした群は見当たらなかった | abs，PDF v2 の §1〜§6，表1〜6 |
| Tianyi Zhang，Mahtab Bigverdi，Ranjay Krishna. "Ablate-to-Validate: Are Vision-Language Models Really Using Continuous Thought Tokens?" arXiv:2605.21642 v1（2026-05-20） | 深度のトークンの位置の隠れ状態を，head を通して，凍結したエンコーダの深度の埋め込みへ回帰させる損失を，言語モデルの損失に足す（式3，§3.5）．推論時に，そのトークンの中身を無作為なものや正解に置き換えても，連続のトークンでは正解率がほぼ変わらない（表3）．"a model may learn to predict visual tokens (e.g., via a visual loss) without using their content when producing the final answer"（§3.1）．損失を外した群は在るが（表8），その群への介入の結果と，標的を無作為にして学習した群は見当たらなかった．付録 B.1 は，報告した連続のトークンの設定で深度の損失の重みを 0 と書き，式3と合わない．既存のモデルでは例外も在る．CoVT の正解率は，latent を分布の外の無作為な値に替えると 76.26% から 21.39% に，ゼロにすると 58.97% に下がり，分布を合わせた無作為な値では 74.65% である（表7） | abs，PDF v1 の §1〜§5，付録 A〜G |
| Robik Shrestha，Kushal Kafle，Christopher Kanan. "A negative case analysis of visual grounding methods for VQA." ACL 2020，pp. 8172–8181．arXiv:2004.05704 v4 の題は "Visual Grounding Methods for VQA are Working for the Wrong Reasons!" | 答えの確率の，画像の領域に対する勾配の感度を，人の示した手がかりに合わせる既存の補助損失（HINT と SCR）を調べる．補助損失なしの群に加え，手がかりを無関係なものや無作為なものに替えた群を置くと，VQA-CPv2 の正解率は，手がかりの中身によらず同じだけ上がる（表1）．"HINT variants trained on random visual cues also show improved correlations"（付録 A.2）．損失が掛かるのは隠れ状態でなく，入力の領域への感度である | ACL 版の全文 |
| Enrico Vompa，Tanel Tammet，Mohit Vaishnav. "Beyond the Linear Separability Ceiling: Aligning Representations in VLMs." arXiv:2507.07574 v4（2026-06-17）．abs の Comments に TMLR に採択とある | 次のトークンの損失に，最終の隠れ状態の平均を，正例と負例の集合の重心へ対照させる損失を足す（付録 H）．ラベルは Bongard 問題の正負である．補助損失なしの LoRA と比べ，最終層の線形分離は上がり，生成の正解率は，条件により上がるか変わらない（表5）．損失の重みを固定して大きくすると，線形分離は 61.63%（重み 0）から 82.25%（重み 1.6）まで上がり続けるが，生成の正解率は 76.00% から，重み 0.1 の 77.50% を頂点に 74.38% へ下がる（付録 N）．ラベルを無作為にした群と，表現への介入・ablation は見当たらなかった | abs，PDF v4 の §1〜§8，付録 A・H・I・N の該当箇所 |
| Haoming Wang，Wei Gao. "Uncovering and Shaping the Latent Representation of 3D Scene Topology in Vision-Language Models." arXiv:2605.07148 v1（2026-05-08） | 答えの交差エントロピーに，物体ごとの隠れ状態の Dirichlet エネルギーの比を足す（式10，式17）．標的は 3 次元の座標から作るグラフで，中間の帯の 5 層に掛ける．学習する head は無い．補助損失なしの LoRA と，標的を画像上の 2 次元の座標にした群が在り，空間の課題の成績は 3 次元の標的でだけ上がる（表1）．要旨は，標準の微調整と競合手法を最大 12.1% 上回ると書く．座標を無作為にした群は見当たらなかった．部分空間が出力を動かすことの確かめ（付録 C）は，正則化する前のモデルで，プローブの読む座標の変化を測ったものである．正則化した後のモデルで，足した性質が答えに使われるかの測定は見当たらなかった | abs，PDF v1 の §1〜§6，付録 C・H・I，付録 B の一部 |
| Rong Li，Shijie Li，Jiangyong Huang，Lingdong Kong，Jiaming Zhou，Dongyue Lu，Zeying Gong，Baoxiong Jia，Junwei Liang，Siyuan Huang. "GeoReader: Learning Latent Geometry for Spatial Reasoning in Vision-Language Models." arXiv:2610.18694 v1（2026-10-13） | latent を 3 次元の基盤モデルの特徴へ合わせて学習した既存のモデルで，latent をゼロにしても別の問いのものに替えても，正解率がほぼ変わらない（表8）．"its answers barely depend on the latents, even though they are trained to match VGGT [57] features"．整合の損失だけを外した群への介入は見当たらなかった．この論文の提案する，幾何の記述文を当てる損失で学習したトークンでは，ゼロにすると正解率が 89.2% から 77.2% に下がる（§4.4） | abs，PDF v1 の §3.3 の冒頭，§4.3〜§4.5 の該当箇所，表8，付録 A.4.5〜A.5.1 の該当箇所 |
| Jiawei Guo，Yu Chen，Xiang Wang，Shuai Li，Xinpei Zhao，Huaxing Liu，Shuai Dong，Feifei Zhai，Yu Zhou. "Beyond Visual Memory: Mechanistic Diagnostics of Latent Visual Reasoning." arXiv:2606.01287 v2（2026-08-26） | 最終層の隠れ状態を視覚の標的へ cosine で合わせる学習を含む 6 つの設定で，latent の中身を替えても，正解率の動きは最大 0.027 である（§4.1）．"A slot state can therefore be visually aligned without functioning as portable memory"（§5.2）．標的を無作為にして学習した群は見当たらなかった | abs，PDF v2 の §3〜§6 |
| You Li，Chi Chen，Yanghao Li，Fanhu Zeng，Kaiyu Huang，Jinan Xu，Maosong Sun. "Imagination Helps Visual Reasoning, But Not Yet in Latent Space." arXiv:2602.22766 v3（2026-09-03）．abs の Comments に ICML 2026 Poster とある | 因果媒介の分析で "Fundamental change on latent tokens Z only results in minimal change on answers Y"（Finding 2）．latent だけから答えを当てると，文だけの推測に劣る（Finding 3）ので，読み取りが高いのに使われない例ではない．例外として，Mirage の第2段のモデルは，latent を 0 に近い値にすると 77.0 から 35.5 に下がる（表4） | abs，PDF v3 の §3 |
| Jitesh Jain，Zhengyuan Yang，Humphrey Shi，Jianfeng Gao，Jianwei Yang. "Elevating Visual Perception in Multimodal LLMs with Visual Embedding Distillation." arXiv:2412.09585 v3（2025-10-17） | 言語モデルの中間層の出力を，予測器を通して，深度・領域分割・生成の特徴へ合わせる．プローブの値と，視覚中心のベンチマークの成績が，ともに上がる．利用への介入と，標的を無作為にした群は見当たらなかった | abs，PDF v3 の §3〜§6，付録 D |
| Andrew Ting Yan Li，Zhuo Li，Zhelin Yang，Zhipeng Dong，Quentin Rouxel，Fei Chen. "Reasoning Without Inference Cost: Latent Semantic Scaffolding for Robot VLA Policies." arXiv:2609.04893 v1（2026-09-04） | 行動トークンの隠れ状態を，2 層の射影 head を通して，操作の段階（approach，grip，rotate，withdraw の固定の語彙）ごとの説明文の T5 の埋め込みへ，cosine 距離で合わせる（式2，重みは 0.1）．head は推論時に捨てる．説明文の全体を一つに平均した標的へ合わせる版の成功率は 85% で，標的を自明な指示文に替えると 58% に下がる（表I．段階ごとの版は 90%）．段階ごとのまとまりの確かめは silhouette の値で，著者は "supporting, not primary, evidence" と書く．対照損失ではなく，標的は段階の説明文の埋め込みである．利用への介入は見当たらなかった | abs，PDF v1 の §III〜§V |

## B．解き方の構造やタスクの種類を，学習に使う

| 書誌 | 確かめた内容 | 読んだ範囲 |
| --- | --- | --- |
| Jiachen Jiang，Yuxin Dong，Jinxin Zhou，Zhihui Zhu. "From Compression to Expression: A Layerwise Analysis of In-Context Learning." arXiv:2505.17322 v2（2025-10-04）．ICLR 2026 の workshop のポスターとしての掲載を確かめた | 事前学習済みの GPT-2 の微調整で，答えの交差エントロピーに対照損失を足す（式18，重み 0.1，温度 0.07）．対照損失は "pulls hidden states from the same task closer while pushing those from different tasks apart" で，掛けるのは "the normalized hidden state of the last token in the intermediate layer"（付録 H），層は第7層である（§6）．ラベルは in-context learning の 5 種のタスクの同一性で，演算子の列のような組み立てられた構造ではない．射影 head の記述は見当たらなかった．交差エントロピーだけの群と比べる．通常の正解率はどちらの群も 100% にしてあり，取り出した表現を例示の無い入力へ注入したときの正解率が "by an average of 20%" 上がる（§6）．第7層の隠れ状態は，対照損失を足した群のほうが "more distinct and tightly clustered" だと，PCA の図で示す（付録 H，図27）．タスク内のばらつきをタスク間の隔たりと比べる指標（TDNV）も下がる（§6，図15）．ラベルを無作為にした群と，通常の順伝播で答えがその層に頼る度合いの測定は見当たらなかった | abs，PDF v2 の §1，§5 の一部，§6，§7，付録 G・H |
| Zhenwen Liang，Jipeng Zhang，Xiangliang Zhang. "Analogical Math Word Problems Solving with Enhanced Problem-Solution Association." EMNLP 2022，pp. 9454–9464．arXiv:2212.00837 v1 | 算数の文章題で，解の木の上位の演算子が同じ問題を対にする（"we collect analogical problem pairs if they have the same top-1 operator (the same root node), or the same top-1 and top-2 operators"，§3.3）．演算子だけを見る理由は "we only consider operator nodes because they imply hidden logic" である．損失は，二つの問題の表現から対か否かを当てる二値の交差エントロピーで，解答器と同時に学習する．掛ける先はエンコーダの問題の表現で，中間層の指定は見当たらなかった．補助損失なしの群より正解率が上がる（表2）．ラベルを無作為にした群と，介入・感度は見当たらなかった | abs，PDF v1 の §1，§3.3〜§3.5，§4.3〜§4.7 |
| Spencer Whitehead，Hui Wu，Heng Ji，Rogerio Feris，Kate Saenko. "Separating Skills and Concepts for Novel Visual Question Answering." CVPR 2021，pp. 5628–5637．arXiv:2107.09106 v1 | VQA の損失に，同じ技能（数える，色を見るなど）の質問を近づける対照損失を足す（"This loss makes the representations of questions with the same skill more similar, regardless of the concepts mentioned."，§4.2）．正例は技能のラベルで決めず，概念の語を伏せた質問の BERT の表現が近い上位 200 問から取る．同じ推論の手順を要する質問への注釈は "A straightforward approach" だが，"This annotation can be readily available on synthetic datasets [27, 30], but not available on datasets involving real-world images and questions" と書く（[27] は GQA，[30] は CLEVR）．掛ける先は，事前学習なしの 6 層の transformer の出力の質問トークンの平均で，学習する 2 層の射影を通す（付録 B）．補助損失なしの群より，未見の組み合わせの正解率が上がる（表3）．正例を無作為にした群と，介入・感度は見当たらなかった | abs，arXiv 版 v1 の §3〜§6，付録 A〜E．CVPR の公式ページは取得できなかった |
| Mikołaj Małkiński，Jacek Mańdziuk. "Multi-Label Contrastive Learning for Abstract Visual Reasoning." IEEE TNNLS 35(2)，2024，pp. 1941–1953．arXiv:2012.01944 v1 | 行列推論の問題を支配する抽象規則をラベルにした，複数ラベル版の supervised contrastive loss（"labels correspond to the rules governing the RPM"，§3）．射影 head が在り，規則を当てる補助損失も足す．モデルは行列推論の専用のもので，言語モデルでも VLM でもない．ラベルを無作為にした群と，介入・感度は見当たらなかった | abs，PDF v1 の §1〜§5 |
| Yibin Shen，Qianying Liu，Zhuoyuan Mao，Fei Cheng，Sadao Kurohashi. "Textual Enhanced Contrastive Learning for Solving Math Word Problems." Findings of EMNLP 2022，pp. 4297–4307．arXiv:2211.16022 v1 | 解の式が一致する（または最も近い）問題を正例，式の違う問題を負例にした対照損失を，BERT のエンコーダの表現に掛け，解答の損失に足す（§3）．補助損失なしの群より正解率が上がる（表2）．層の指定，射影 head，ラベルを無作為にした群，介入・感度は見当たらなかった | abs，PDF v1 の §1〜§5 |
| Mingyue Liu，Ryo Ueda，Zhen Wan，Katsumi Inoue，Chris G. Willcocks. "Neuro-Symbolic Contrastive Learning for Cross-domain Inference." ICLP 2024，EPTCS 416，2025，pp. 78–94．arXiv:2502.09213 v1 | 同じ論理の規則の型を持つ前提と仮説の組を正例にした対照損失を，BERT-base と RoBERTa-base の表現に掛ける（"The hard positive example pairs share an identical logic meta-rule yet originate from distinct domains."，§3.1）．層の指定，ラベルを無作為にした群，介入・感度は見当たらなかった | abs，PDF v1 の §1〜§5 |
| Yiyao Li，Lu Wang，Jung Jae Kim，Chor Seng Tan，Ye Luo. "On the Selection of Positive and Negative Samples for Contrastive Math Word Problem Neural Solver." EDM 2024，pp. 96–106 | 式の木の重み付きの距離で正例と負例を選び，BERT のエンコーダの表現に三つ組の損失を掛ける．正例の選び方によっては，対照損失を足すと正解率が下がる（"In some cases, models trained with these training sets even experienced a decrease in performance after introducing contrastive loss."，§4.3）．無作為なラベルの群と，介入・感度は見当たらなかった | 公式ページ，PDF の §1〜§5 |
| Liu Yang，Ziqian Lin，Kangwook Lee，Dimitris Papailiopoulos，Robert Nowak. "Task Vectors in In-Context Learning: Emergence, Formation, and Benefit." arXiv:2501.09240 v1（2025-01-16）．掲載先は確かめていない | 指定した層の隠れ状態を，例示の無い入力へ注入して答えを当てさせる補助損失を足す（"To promote strong task vectors encoded at a prescribed location within the model, we propose an auxiliary training mechanism based on a task vector prompting loss (TVP-loss)."，要旨）．タスクのラベルは使わず，対照損失でもない．モデルは一から学習する小型の transformer が中心である．合成の課題では，通常の正解率は補助損失なしの群と並び（図6），注入の性能が上がる（§4.2）．ほかのデータでは，通常の正解率も上がる（§5，図7・図8）．注入の性能は，損失が直に最適化する量である | abs，PDF v1 の §1，§3〜§6，付録 C の一部 |
| Yash Kant，Abhinav Moudgil，Dhruv Batra，Devi Parikh，Harsh Agrawal. "Contrast and Classify: Training Robust VQA Models." ICCV 2021，pp. 1604–1613．arXiv:2010.06087 v2 | 同じ正解を持つ標本と質問の言い換えを正例とし，言い換えの正例に高い重みを与える Scaled Supervised Contrastive Loss を，交差エントロピーと併せて最適化する．損失は，視覚と言語を融合した表現 h を射影した z = g(h) に掛ける．VQA val は 66.31（逆翻訳増強＋交差エントロピー）→ 66.98 | abs，書誌ページ，PDF v2 の §1・§3・§4.2・§4.4・§5.2・表1・表2 |
| Chenchen Jing，Yunde Jia，Yuwei Wu，Xinyu Liu，Qi Wu. "Maintaining Reasoning Consistency in Compositional Visual Question Answering." CVPR 2022，pp. 5099–5108 | GQA の正解のシーングラフと functional program から部分質問を作り，答えの予測が一貫しないことを罰する制約を足す | 書誌ページ，PDF の要旨・§3.4・§4.1 |

## C．読めることと使われることの食い違い

2026-11-13 に確かめた分で，2027-01-01 には探し直していない．

**VLM，または視覚モデル．** 要旨の範囲では，観察か事後の介入が中心である．Liao・Shen・Cao・Chua は，学習した低ランクの編集も扱う．

- Runyu Zhou，Qi Zhang，Yisen Wang. "Diagnosing Visual Ignorance in Vision-Language Models." arXiv:2606.06890 v2（2026-09-27）．正答に必要な視覚証拠は中間層から既に読み出せるが，デコーダの最後の数層に至るまで出力にほとんど影響しない．（abs のみ）
- Chih-Ting Liao，Fei Shen，Xin Cao，Tat-Seng Chua. "Decodable Is Not Grounded: A Vision-Ablation Arbiter for VLM Spatial Reasoning." arXiv:2606.31257 v1（2026-06-30）．空間推論で，steering で確かめた線形プローブでも，VLM が画像に基づいているものを系統的に過大評価しうる．対照は，画像を灰色の無地に置き換えるものである．（abs のみ）
- Zeyu Wang，Xinming Xu. "Knowing Isn't Always Saying: When Do Spatial Encodings Reach Answers in Vision-Language Models?" arXiv:2608.22916 v1（2026-08-24）．abs の Comments に EMNLP 2026 Main Conference に採択とある．10 の VLM で direction patching を行い，答えの logit への因果的影響は中〜深層でのみ現れる．（abs のみ）
- Farhad Nooralahzadeh，Omid Rohanian，Yi Zhang，Jonathan Fürst，Kurt Stockinger. "Arbitration Failure, Not Perceptual Blindness: How Vision-Language Models Resolve Visual-Linguistic Conflicts." arXiv:2604.09364 v2（2026-04-13）．見たものを報告できず誤答するモデルも，正答するモデルと同じ強さで視覚証拠を符号化している（著者の語で Encoding-Grounding Dissociation）．（abs のみ）
- Stephanie Fu，Tyler Bonnen，Devin Guillory，Trevor Darrell. "Hidden in plain sight: VLMs overlook their visual representations." arXiv:2506.08008 v1（2025-06-09）．深度推定や対応点などの視覚中心のベンチマークで，VLM は自身の視覚エンコーダより大幅に劣る．（abs のみ）
- Benlin Liu，Amita Kamath，Madeleine Grunde-McLaughlin，Winson Han，Ranjay Krishna. "Visual Representations inside the Language Model." arXiv:2510.04819 v1（2025-10-06）．abs の Comments に COLM 2025 に採択とある．BLINK の Art Style の問の 33.3% で，言語モデルの中にある知覚の情報が出力に現れない．（abs のみ）
- Lianghuan Huang，Yingshan Chang. "Causality ≠ Decodability, and Vice Versa: Lessons from Interpreting Counting ViTs." arXiv:2510.09794 v1（2025-10-10）．物体の数え上げで微調整した ViT で，中間層の物体トークンは読みにくいのに因果的影響が強く，最終層の物体トークンは正確に読めるのに機能しない．（abs のみ）
- Hongxuan Wu，Yukun Zhang，Xueqing Zhou. "How Vision Becomes Language: A Layer-wise Information-Theoretic Analysis of Multimodal Reasoning." arXiv:2602.15580 v1（2026-02-17）．LLaVA-1.5-7B と LLaVA-1.6-7B を，6 つの GQA の推論タスクで，層ごとの Partial Information Decomposition により分析する．（abs のみ）

**テキストの言語モデルほか．**

- Devesh Tiwari，Camille Davis，Shivank Sinha，Talia Weaver，Aditya Shah，Maheep Chaudhary. "Decodability is Not Causality: Dissociating Probe Readouts from Behavioral Drivers via SAE Decomposition." arXiv:2609.18080 v1（2026-09-16）．Gemma2-9B-Instruct の真偽プローブで，プローブに沿う特徴の順位と，振る舞いへの勾配感度が高い特徴の順位は，弱くしか重ならない（約 12%，Spearman ρ = 0.10）．（abs のみ）
- Fabrizio Davide，Francesco Collova. "Knowing, and Saying It Only When Asked: LLM Endognostics and the Schizognosis of Minerva-7B." arXiv:2609.22219 v1．Jacobian lens を用いる．第10層の線形プローブは精度 77% だが，その方向を直交 ablation しても回復率は 0% である（原文 "a 0% recovery rate"）．abs ページの投稿日は 2026-09-02 で，番号の並びと合わない．（abs のみ）
- Wenlong Wang，Fergal Reid. "Looped Transformers under the Jacobian Lens: Does the Global Workspace Survive Recurrence?" arXiv:2609.01924 v1（2026-09-01）．Jacobian lens を反復型の構造に拡張する．（abs のみ）

## D．表現に損失を掛ける微調整と，微調整による表現の変化

足した性質が使われるかを問うていない研究である．

| 書誌 | 確かめた内容 | 読んだ範囲 |
| --- | --- | --- |
| Andy Zou，Long Phan，Justin Wang，Derek Duenas，Maxwell Lin，Maksym Andriushchenko，Rowan Wang，Zico Kolter，Matt Fredrikson，Dan Hendrycks. "Improving Alignment and Robustness with Circuit Breakers." arXiv:2406.04313 v4（2024-07-12）．掲載先は確かめていない | 有害な過程に関わる表現を，元の表現と直交する方向へ最適化する（余弦類似度に ReLU を掛けた損失，LoRA）．言語モデルの実験（Mistral-7B-Instruct-v2，Llama-3-8B-Instruct）では第10層と第20層を，マルチモーダルの実験（LLaVA-NeXT-Mistral-7B）では第16層を対象にする | abs，PDF v4 の §3・Algorithm 1・付録 C.1〜C.3.1 |
| Luke Bailey，Alex Serrano，Abhay Sheshadri，Mikhail Seleznyov，Jordan Taylor，Erik Jenner，Jacob Hilton，Stephen Casper，Carlos Guestrin，Scott Emmons. "Obfuscated Activations Bypass LLM Latent-Space Defenses." arXiv:2412.09565 v2（2025-02-08） | 論文の中心は，入力の接尾辞を最適化する攻撃である．有害性を分類するプローブに対し，著者の攻撃は，recall を 100% から 0% に下げつつ jailbreak 率 90% を保てることが多い（"often"）．複雑な課題（SQL のコードを書く）では，難読化がモデルの性能を下げる．学習で表現を動かす実験も二つ在る．一つは，振る舞いの損失に，引き金つきの入力の活性に対する監視器の得点を下げる項と，正常な入力の活性を元のモデルに近く保つ項を足した微調整で（式3），入力に掛けるプローブの recall は 100% から 0% になる（§4.2，図10）．もう一つは，凍結したプローブが攻撃を受けても正しく分類するようモデルを更新する学習で，"does not achieve robustness against obfuscation"（§6.2）である．プローブの読む性質が出力に使われるかを問う測定は見当たらなかった | abs，PDF v2 の §4.1〜§4.3，§6.1〜§6.3，図10，付録 B.1・D.1 |
| Nihal Jain，Dejiao Zhang，Wasi Uddin Ahmad，Zijian Wang，Feng Nan，Xiaopeng Li，Ming Tan，Ramesh Nallapati，Baishakhi Ray，Parminder Bhatia，Xiaofei Ma，Bing Xiang. "ContraCLM: Contrastive Learning For Causal Language Model." ACL 2023，pp. 6436–6459．arXiv:2210.01185 v2（2023-05-02．v1 の題は "ContraGen: Effective Contrastive Learning For Causal Language Model"） | デコーダの最終の隠れ層の表現に，トークン単位と系列単位の対照損失を，因果言語モデルの損失に足して掛ける | abs（v1・v2），ACL Anthology の BibTeX，PDF v2 の §3.3・付録 A |
| Lingfang Li，Procheta Sen，Shubham Das，Danushka Bollegala. "Decoupling Internal Representational Changes and Causal Importance in Fine-Tuned Large Language Models." arXiv:2609.21113 v2（2026-09-23）．abs の Comments に AACL-IJCNLP 2026 に採択とある | 通常の微調整（全パラメタ）を調べる．表現に掛ける補助損失は見当たらなかった．Edge Attribution Patching（EAP）で特定した課題に関わる成分の層ごとの分布は，微調整で表現が最も大きく変わる層と，ほぼ相関しない（要旨 "largely uncorrelated"） | abs，PDF v2 の §1〜§3.2，§4，§5 の一部，結論 |

## E．要旨を中心に確かめた論文（2027-01-01）

書誌は arXiv の abs ページか公式の書誌ページで確かめ，筆頭著者と題と番号だけを記す．掲載先は，abs の Comments か書誌ページの記載による．内容は要旨の記述で，対照群と，使われるかの測り方は，本文で確かめていない．E3 で「本文の一部」と書いたものだけは，語の検索で当たった箇所を本文で見た．

### E1．VLM・視覚モデル・行動モデル

| 論文 | 要旨にあること |
| --- | --- |
| Zhengfeiyang Zhang ら．"Representation Alignment Is Only as Good as the Teacher's Behavioral Structure." arXiv:2611.29483 v2（2026-12-06） | ロボットの行動モデルの中間の特徴を 14 の教師へ整合する．どの教師も成功率を 1 点より多くは上げず，乱れのある条件では 10〜39 点下げる |
| Chaoran Zhu ら．"Relational Spatial Alignment for Vision-Language-Action Models." arXiv:2610.24705 v1（2026-10-17） | 3 次元の教師への直接の整合は，低ランクの正則化として働き，"severe rank collapse" を招くと言う．代わりに対ごとの関係を合わせる |
| Dongyao Zhu ら．"Leveraging Latent Visual Reasoning in Silence." arXiv:2605.18641 v2（2026-09-28）．NeurIPS 2026 | latent トークンを雑音に替えるか除いても "causes little performance degradation" |
| Suhyeong Park ら．"Reason Through the Latent! Making Latent Visual Reasoning Necessary." arXiv:2609.06746 v3（2026-09-11） | "visual information being present in a latent state does not imply that the model actually relies on that state when producing its answer"．構造で依存を強い，介入で確かめる |
| Xi Xiao ら．"Rethinking Latent Visual Reasoning: Grounding Latent Reasoning in Visual Evidence." arXiv:2609.34563 v1（2026-09-28） | latent トークンは，正答を変える画像の変化に弱くしか反応しない．合う証拠と合わない証拠を対照させて教える |
| Jin Cui ら．"Retrieve, Integrate, and Synthesize: Spatial-Semantic Grounded Latent Visual Reasoning." arXiv:2605.07106 v1（2026-05-08） | latent の軌跡は "often bypassed during answer generation" と言い，位置と意味の教師に加え，attention を段階的に絞って因果の役割を強いる |
| Zhuofan Ying ら．"VisFIS: Visual Feature Importance Supervision with Right-for-the-Right-Reason Objectives." arXiv:2206.11212 v2（2022-10-25）．NeurIPS 2022 | 特徴の重要度を教える効果が無作為の教師でも残る，という先行の結果を受けて，四つの目的を置く |
| Parsa Esmaeilkhani ら．"Logit Lens Supervision for Patch-Level Explanations in Vision-Language Models." arXiv:2602.01530 v2（2026-08-11） | 物体の視覚トークンを，その物体を表す語彙へ直に合わせる補助損失．局在と幻覚の指標が上がり，VQA の成績は保つ |
| Davide Caffagni ら．"Mind the Heads: Topological Representation Alignment for Multimodal LLMs." arXiv:2606.23885 v2（2026-12-11）．NeurIPS 2026 | attention のヘッドごとに，近傍の構造を対照損失で外部の視覚エンコーダへ合わせる |
| Enguang Wang ら．"Predictive Regularization Against Visual Representation Degradation in Multimodal Large Language Models." arXiv:2603.20808 v1（2026-03-21）．CVPR 2026 | 中間層の視覚の特徴に，初めの視覚の特徴を予測させる正則化．視覚と言語の課題の成績が上がる |

### E2．言語モデルと一般のニューラルネット

| 論文 | 要旨にあること |
| --- | --- |
| Yihuai Hong ら．"Manifold Pretraining Engineering: Right Geometry, Right Time, Right Place." arXiv:2611.38504 v1（2026-11-28） | 各項目の表現を標的の多様体の上の点へ寄せる補助損失を，言語モデルの事前学習に足す．小さなモデルの足し算の正解率が上がる |
| Xiaoyan Bai ら．"Why Can't Transformers Learn Multiplication? Reverse-Engineering Reveals Long-Range Dependency Pitfalls." arXiv:2510.00184 v1（2025-09-30） | 途中の和を線形回帰のプローブで当てる補助損失を足すと，通常の微調整では学べない多桁の掛け算を学べる |
| Ananjan Nandi ら．"Sneaking Syntax into Transformer Language Models with Tree Regularization." arXiv:2411.18885 v2（2025-03-23）．NAACL 2025 | 構文木の括りを，隠れ状態の直交の制約に直した補助損失．構文の汎化が上がる |
| Goran Glavaš，Ivan Vulić. "Is Supervised Syntactic Parsing Beneficial for Language Understanding Tasks? An Empirical Investigation." EACL 2021，pp. 3090–3104 | 構文解析を中間の学習で教え込んでから，言語理解の課題で微調整する．効果は "very limited and inconsistent" |
| Jing Huang ら．"Inducing Character-level Structure in Subword-based Language Models with Type-level Interchange Intervention Training." arXiv:2212.09897 v2（2023-12-19）．Findings of ACL 2023 | interchange intervention training を文字の変数に広げ，部分語の言語モデルに文字の表現を作る |
| Zhengxuan Wu ら．"Causal Proxy Models for Concept-Based Model Explanations." arXiv:2209.14279 v1（2022-09-28） | 介入すると元のモデルの反実仮想の振る舞いを再現する表現を，学習で作る |
| J. Clayton Kerce. "Engineering Verifiable Modularity in Transformers via Per-Layer Supervision." arXiv:2603.18029 v1（2026-03-08） | 各層に予測の損失を掛けると，ablation の効果が，同じ構造で通常の目的の群の 5〜23 倍になる |
| Ji Dai ら．"Can Representation Diagnostics Guide Further Training?" arXiv:2612.05179 v1（2026-12-03） | 物理の予測で，同じ系の履歴の表現を一致させる損失を足す．別の系の履歴を誤って組にして事前学習したモデルにこの損失を足すと，"drag becomes easier to decode while prediction error temporarily rises" |
| Belinda Z. Li ら．"Language Modeling with Latent Situations." arXiv:2212.10012 v1（2022-12-20） | 状態の変数を隠れ表現に符号化するよう教師し，生成の一貫性が良くなる |
| Rohan Gupta，Erik Jenner. "RL-Obfuscation: Can Language Models Learn to Evade Latent-Space Monitors?" arXiv:2506.14261 v4（2026-02-26） | 振る舞いを保ったまま潜在の監視器を避けるよう，強化学習で微調整する |
| Jan Wehner，Mario Fritz. "Probe-based Fine-tuning for Reducing Toxicity." arXiv:2510.21531 v1（2025-10-24） | プローブを学習の信号にする．プローブにもとづく選好の最適化は，分類器にもとづく方法より，プローブでの検出を保つ |
| Alex Cloud ら．"Gradient Routing: Masking Gradients to Localize Computation in Neural Networks." arXiv:2410.04332 v2（2024-11-29） | データごとに勾配を隠し，能力を決めた部分に閉じ込める．その部分の ablation で忘れさせられる |
| Alexandra Abbas ら．"Latent Adversarial Training Improves the Representation of Refusal." arXiv:2504.18872 v1（2025-04-26） | latent adversarial training の後，拒否の表現は少数の成分に集まる |
| Helena Casademunt ら．"Steering Out-of-Distribution Generalization with Concept Ablation Fine-Tuning." arXiv:2507.16795 v2（2025-11-09） | 望まない概念の向きを，微調整のあいだ線形の射影で除き続ける |
| Chung-En Sun ら．"Concept Bottleneck Large Language Models." arXiv:2412.07992 v4（2025-09-07）．ICLR 2025 | 概念の層を言語モデルに組み込み，そのニューロンで検出と生成の制御ができる |

### E3．解き方の構造やタスクの種類

| 論文 | 要旨にあること |
| --- | --- |
| Jinghui Qin ら．"Template-Based Contrastive Distillation Pretraining for Math Word Problem Solving." IEEE TNNLS 35(9)，pp. 12823–12835 | "conducting supervised contrastive learning based on the symbolic solution templates, which can represent the underlying solving logic in the problems"．解の型をラベルにした supervised contrastive learning で，層・射影・対照群は分からない |
| David G. T. Barrett ら．"Measuring abstract reasoning in neural networks." ICML 2018．arXiv:1807.04225（本文の一部） | 行列推論で，関係・対象・属性を当てる補助損失を足すと，正解率が上がる．対照損失ではない |
| Zhenwen Liang ら．"MWP-BERT: Numeracy-Augmented Pre-training for Math Word Problem Solving." Findings of NAACL 2022．arXiv:2107.13435（本文の一部） | 解の木の二つの数量のあいだの演算子を当てる事前学習の損失．対照損失ではない |
| Runxin Sun ら．"Towards Better Quantity Representations for Solving Math Word Problems." ACM TALLIP 23(7)，2024 | 数量のあいだの関係（演算子）を当てる補助課題 |
| Ting Lu ら．"Improving Math Word Problems Solver with Logical Semantic Similarity." IJCNN 2023 | 式の型が同じで話題の違う問題文の類似を使う．損失の形は要旨から分からない |
| Wenqi Zhang ら．"Multi-View Reasoning: Consistent Contrastive Learning for Math Word Problem." Findings of EMNLP 2022．arXiv:2210.11694 | 同じ問題の二つの解き方の見方を揃える．問題どうしを構造で束ねない |
| Shan Wu ら．"Semantic-aware Contrastive Learning for More Accurate Semantic Parsing." EMNLP 2022．arXiv:2301.07919 | 意味表現が一致する例を近づける．構造の型の一致ではない |
| Qiming Bao ら．"Abstract Meaning Representation-Based Logic-Driven Data Augmentation for Logical Reasoning." Findings of ACL 2024，pp. 5914–5934 | 論理の構造から作った文で対照学習する．推論の型のラベルではない |
| Yang Shi ら．"Question Type Guided Attention in Visual Question Answering." arXiv:1804.02088 | VQA で，質問の型を当てる補助の課題を足す．対照損失ではない |
| Spencer Whitehead ら．"Learning from Lexical Perturbations for Consistent Visual Question Answering." arXiv:2011.13406 | 語を入れ替えた質問の対で，推論の過程を揃える |
| Chuanhao Li ら．"Compositional Substitutivity of Visual Reasoning for Visual Question Answering." ECCV 2024，LNCS 15106，pp. 143–160（本文の一部） | 同義の質問・画像を正例にした対照損失．正例は構造の一致ではない |
| Anh-Cat Le-Ngo ら．"Logically Consistent Loss for Visual Question Answering." arXiv:2011.10094 | 答えのあいだの論理の整合を損失で課す．表現のラベルではない |
| Sameer Dharur ら．"SOrT-ing VQA Models : Contrastive Gradient Learning for Improved Consistency." arXiv:2010.10038 | 推論の質問と部分の質問の関係を，勾配の対照で教える |
| Tianyi Lorena Yan ら．"Contrastive Instruction Tuning." Findings of ACL 2024．arXiv:2402.11138（本文の一部） | 言語モデルの隠れ表現への補助の対照損失．正例は指示の言い換えで，タスクの種類ではない |
| Seungwook Han ら．"Emergence and Effectiveness of Task Vectors in In-Context Learning: An Encoder Decoder Perspective." arXiv:2412.12276（本文の一部） | タスクの読み取りやすさと性能の関係を測る．補助損失は無い |

## F．学習済みのモデルの表現を，後から書き換える研究の代表

本研究は，学習で重みを変えて表現を動かす．ここに置くのは，重みを学習し直さずに推論時の表現を動かす研究である．網羅していない．選び方は二通りである．活性への加算から単一の向きの除去までの系統は，手法を提案した論文を選んだ（提案であることは，各論文の自称と参照関係の範囲でしか確かめていない）．VLM の操舵と批判的な評価は，見つけた中から選んだ．被引用数では比べていない．どの論文も，介入した表現に答えがどれだけ頼るかを測っているかは，確かめていない．

| 系統 | 書誌 | 手の加え方と，学習の有無 | 読んだ範囲 |
| --- | --- | --- | --- |
| 活性への加算 | Alexander Matt Turner，Lisa Thiergart，Gavin Leech，David Udell，Juan J. Vazquez，Ulisse Mini，Monte MacDiarmid. "Steering Language Models With Activation Engineering." arXiv:2308.10248 v5（2024-10-10）．掲載先は確かめていない | 対になるプロンプトの活性の差を，推論時に，ある層の入力の残差ストリームへ係数を掛けて足す．学習はしない（"it does not require any machine optimization and works with a single pair of data points"，abs） | abs，PDF v5 の §1〜§6 |
| 活性への加算 | Kenneth Li，Oam Patel，Fernanda Viégas，Hanspeter Pfister，Martin Wattenberg. "Inference-Time Intervention: Eliciting Truthful Answers from a Language Model." NeurIPS 2023．arXiv:2306.03341 v6 | 線形プローブの精度で選んだ少数の注意ヘッドの出力を，真の側の向きへずらす（"shifting model activations during inference, following a set of directions across a limited number of attention heads"，abs）．モデルの重みは学習せず，向きを決める線形分類器だけを当てはめる | abs，PDF v6 の §3.2〜§6 |
| 活性への加算（先行） | Nishant Subramani，Nivedita Suresh，Matthew Peters. "Extracting Latent Steering Vectors from Pretrained Language Models." Findings of ACL 2022，pp. 566–581．arXiv:2205.05124 v1 | 凍結した GPT-2 の隠れ状態に足す固定長のベクトルを，目標の文ごとに勾配降下で求める | abs，PDF v1 の手法の段落 |
| 介入だけを学習 | Zhengxuan Wu，Aryaman Arora，Zheng Wang，Atticus Geiger，Dan Jurafsky，Christopher D. Manning，Christopher Potts. "ReFT: Representation Finetuning for Language Models." NeurIPS 2024．arXiv:2404.03592 v3 | 選んだ層と位置の隠れ状態に，低ランクの部分空間の中だけの編集を掛ける．モデルは凍結し，編集のパラメタを下流の課題の損失で学習する（"the parameters of the LM are frozen"，§3.2） | abs，PDF v3 の §3.2，§3.3，§4 の一部 |
| 重みの局所的な編集 | Kevin Meng，David Bau，Alex Andonian，Yonatan Belinkov. "Locating and Editing Factual Associations in GPT." NeurIPS 2022．arXiv:2202.05262 v5 | 活性でなく重みを書き換える．中間層の 1 つの MLP の重みに，ランク 1 の更新を式で加える（"we modify feed-forward weights to update specific factual associations using Rank-One Model Editing (ROME)"，abs）．再学習はしない | abs，PDF v5 の §3.1，§3.3 の一部 |
| 重みの局所的な編集 | Kevin Meng，Arnab Sen Sharma，Alex Andonian，Yonatan Belinkov，David Bau. "Mass-Editing Memory in a Transformer." ICLR 2023．arXiv:2210.07229 v2 | 複数の MLP の層の重みに，多数の新しい対応を分けて書き込む．再学習はしない | abs，PDF v2 の §4，§5.2 |
| 概念の消去 | Shauli Ravfogel，Yanai Elazar，Hila Gonen，Michael Twiton，Yoav Goldberg. "Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection." ACL 2020，pp. 7237–7256．arXiv:2004.07667 v2 | 消したい属性を当てる線形分類器を学習し，表現をその零空間へ射影する操作を繰り返す（"repeated training of linear classifiers that predict a certain property we aim to remove, followed by projection of the representations on their null-space"，abs）．符号化器は学習しない | abs，PDF v2 の §4，§6 の該当段落 |
| sparse autoencoder の特徴 | Adly Templeton ほか 25 名．"Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet." Transformer Circuits Thread（公開 2024-05-21）．arXiv:2605.29358 v1（2026-05-28） | 中間層の残差ストリームを sparse autoencoder で分け，1 つの特徴の値を固定して下流を計算する（"we clamp the activity of a specific feature in the SAE to a specific value, and leave the error term unchanged"，付録 D）．モデルの重みは変えない．読んだ範囲では，効き目の根拠は生成の例である | abs，PDF v1 の該当段落と付録 D の該当段落 |
| VLM の操舵 | Sheng Liu，Haotian Ye，James Zou. "Reducing Hallucinations in Large Vision-Language Models via Latent Space Steering." ICLR 2025．arXiv:2410.15778 v2 は著者が 4 人（Lei Xing を含む）で，題に "Large" が無い | 画像の一部を隠した版との表現の差から作った向きを視覚符号化器の全層に，幻覚の有無の説明文の差から作った向きをテキストデコーダに足す．重みは学習せず，向きは 50 例から前もって求める | arXiv v2 の §4，両版の §1，§5.1〜§5.2 の該当段落 |
| VLM の操舵 | Zhuowei Li，Haizhou Shi，Yunhe Gao，Di Liu，Zhenting Wang，Yuxiao Chen，Ting Liu，Long Zhao，Hao Wang，Dimitris N. Metaxas. "The Hidden Life of Tokens: Reducing Hallucination of Large Vision-Language Models via Visual Information Steering." ICML 2025．arXiv:2502.03628 v2 | 画像トークンを含む入力と除いた入力の，最後のトークンの残差ストリームの差を，生成の各ステップで全層の残差ストリームに足す．学習はしない（"a training-free inference-time intervention framework"，abs） | abs，PDF v2 の §2.3，§2.4 の冒頭 |
| 単一の向きの除去 | Andy Arditi，Oscar Obeso，Aaquib Syed，Daniel Paleka，Nina Panickssery，Wes Gurnee，Neel Nanda. "Refusal in Language Models Is Mediated by a Single Direction." NeurIPS 2024．arXiv:2406.11717 v3 | 有害な指示と無害な指示の残差ストリームの平均の差から 1 本の向きを選び，全層・全位置で射影により除くか，足す．勾配による学習はしない（"erasing this direction from the model's residual stream activations prevents it from refusing harmful instructions, while adding this direction elicits refusal on even harmless instructions"，abs） | abs，PDF v3 の §2.4〜§4 の該当段落 |
| 操舵の批判的な評価 | Daniel Tan，David Chanin，Aengus Lynch，Dimitrios Kanoulas，Brooks Paige，Adria Garriga-Alonso，Robert Kirk. "Analyzing the Generalization and Reliability of Steering Vectors." arXiv:2407.12404 v8．NeurIPS 2024 の版は題の綴りと著者の順が違う | 対照的なプロンプトの活性の差を足す操舵を，40 のデータセットで評価する．"steering vectors have substantial limitations both in- and out-of-distribution. In-distribution, steerability is highly variable across different inputs."（abs） | abs，PDF v8 の §1，§3〜§6 の冒頭 |
| 操舵の批判的な評価 | Zhengxuan Wu，Aryaman Arora，Atticus Geiger，Zheng Wang，Jing Huang，Dan Jurafsky，Christopher D. Manning，Christopher Potts. "AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders." ICML 2025．arXiv:2501.17148 v3 | ランク 1 の向きを足す操舵の諸手法を，プロンプトや微調整と比べる．"For steering, we find that prompting outperforms all existing methods, followed by finetuning."（abs） | abs，PDF v3 の §1，§3〜§7 の一部 |

重みを学習し直さない操作のうち，タスクベクトルと関数ベクトル，LEACE，局在と編集の関係は，個別の要約が [README.md](README.md) の目録にある．

## 探索の記録（2027-01-01）

どの検索も 2027-01-01 に行った．クエリは原文のままである．矢印の後は，その検索や被引用で拾い，この控えに載せた論文である．矢印の無いものは，載せた論文を新しくは拾っていない（ほかの検索でも拾った論文が，もう一度出たものはある）か，拾った論文を記録していない（その旨をその場に書いた）．どこで拾ったかを記録していない論文は，領分ごとに末尾に挙げる．2026-11-13 の分に在った Liao ら，Wang & Gao，Bailey ら，Lingfang Li らは，検索を経ずに本文を読んだ．

### VLM・視覚・行動モデルの領分

**arXiv の検索ページ**（要旨を対象，語は AND，最大 50 件）．括弧の中は，返った題と要旨の数である．クエリごとに拾った論文は記録していない．arXiv の robots.txt は，このページの自動の取得を禁じている．この領分では気づかずに使ったので，次からは使わない．

- `"representation alignment" "multimodal large language models" intermediate`（2）
- `"auxiliary loss" "hidden states" "vision-language"`（1）
- `"intermediate supervision" "vision-language"`（8）
- `"latent visual reasoning"`（30）
- `contrastive "hidden states" "vision-language" fine-tuning`（2）
- `"internal representations" regularization "vision-language models"`（4）
- `"supervised contrastive" "vision-language" reasoning`（3）
- `"visual representation alignment"`（10）
- `"representation supervision" multimodal`（5）
- `probing "auxiliary loss" "vision-language"`（2）
- `"reconstructive visual instruction tuning"`（2）
- `MLLM "intermediate layer" alignment loss visual tokens`（2）
- `"multimodal large language models" "internal visual representations" supervision`（1）
- `"question type" contrastive visual question answering representation`（1）
- `"task vectors" vision-language fine-tuning loss`（3）
- `decodable "not used" vision-language training loss`（42）
- `"representation regularization" "vision-language models"`（1）
- `"latent supervision" multimodal reasoning`（2）
- 次の 21 本は 0 件だった：`MLLM "intermediate layers" align "vision foundation" features`，`spatial representation alignment VLM "3D foundation model" features`，`"functional program" contrastive visual question answering`，`"reasoning type" contrastive multimodal representation`，`probe accuracy increases causal intervention "vision-language" auxiliary supervision`，`"latent tokens" causal intervention multimodal training objective bypass`，`"auxiliary supervision" "does not" use latent vision-language causal`，`"shuffled" targets control auxiliary loss vision-language`，`"random targets" auxiliary alignment vision-language`，`"representation alignment" causal spatial "vision-language model" fine-tuning probe`，`alignment loss "shuffled-target" vision-language`，`attention alignment loss grounding "does not" VLM controls mask supervision`，`"linear separability" vision-language contrastive reasoning`，`"auxiliary" "hidden states" "multimodal large language model" supervision loss layers`，`distillation hidden states "intermediate layers" "multimodal large language models" visual encoder embedding loss`，`"contrastive loss" "hidden representations" "large vision-language models" hallucination`，`"concept" supervision "intermediate layer" VLM spatial probe loss "causal"`，`"3D" geometry "feature alignment" "visual tokens" MLLM "intermediate"`，`"auxiliary task" probing "causally" vision transformer representation training`，`"decodability" training "auxiliary" causal use neural network vision`，`"readable" "not used" OR "unused" vision-language fine-tuning probe`

**WebSearch**（1 クエリにつき 10 件を見た）．

- `auxiliary loss on intermediate layer hidden states of vision-language model probing accuracy improves but representation not causally used by answer ablation` → Jitesh Jain ら（2412.09585）
- `supervised contrastive loss intermediate layer hidden states LLaVA question type reasoning type label VQA fine-tuning` → Zhang・Bigverdi・Krishna
- `arXiv 2026 VLM fine-tuning auxiliary representation loss "random" or "shuffled" target control, does improved alignment cause accuracy gain? causal ablation of aligned layer` → Brady ら，Vompa ら，Zhengfeiyang Zhang ら，Andrew Ting Yan Li ら
- `spatial representation alignment loss VLM linear probe improves but model does not use; activation patching after auxiliary spatial supervision vision-language model` → Chaoran Zhu ら
- `auxiliary loss supervises internal representations of VLM during fine-tuning; "better probing" does not translate to task performance; shuffled labels control; hidden states spatial or depth supervision` → Spatial Forcing（2510.12276．被引用を辿る元にした）
- `contrastive loss on hidden states of multimodal LLM grouped by reasoning skill or question type, program-based positives, compositional VQA GQA representation learning 2025 2026`
- `REPA-style representation alignment multimodal LLM random encoder target control ablation "random" teacher regularization effect visual tokens alignment layer 16`
- `vision transformer auxiliary concept supervision intermediate representation causal use ablation "encoded but not used" training loss image classifier`
- `question-type or skill-label contrastive objective hidden states MLLM "hidden state" clustering by task during fine-tuning "task identity" representation vision-language model answer causal`
- `VLA vision-language-action auxiliary loss representation "linearly decodable" but policy ignores, causal intervention, trained with and without auxiliary objective 2026 arXiv`
- `"Causal Localization" OR "causal role" auxiliary grounding loss VLM hidden state spatial supervision intervention after fine-tuning model reliance representation NeurIPS 2026 EMNLP 2026` → Esmaeilkhani ら
- `VQA visual grounding supervision random or irrelevant cues same improvement regularization effect "negative case analysis" neural module program supervision attention faithful use` → Shrestha ら
- `injecting a linearly decodable feature via auxiliary loss into vision model or multimodal model does not change behavior; "probe accuracy" increased by training, causal reliance unchanged, interpretability of auxiliary objectives`
- `supervised contrastive learning labels question program operators VQA transformer intermediate representation "reasoning operations" CLEVR GQA contrastive multimodal` → Whitehead ら

**被引用**（Semantic Scholar の citations）．括弧の中は件数である．題を見て，当たりそうなものだけ要旨を読んだ．

- VIRAL（55），cosine-misleads（3），latent-bypass（14），hidden-instability（6），Wang & Gao（3）．どの論文を拾ったかを記録していない
- Jitesh Jain ら 2412.09585（12），Zhang・Bigverdi・Krishna（5），Vompa ら（0），Guo ら（11）
- Ross 2410.09575（72） → Caffagni ら，Enguang Wang ら
- You Li ら 2602.22766（21） → Rong Li ら（GeoReader），Dongyao Zhu ら，Park ら，Xiao ら
- Xin Zhang ら 2605.02735（11） → Guo ら
- Shrestha ら（31） → Ying ら
- Spatial Forcing 2510.12276（286．題を語で絞って見た） → Chen ら，Zhengfeiyang Zhang ら，Chaoran Zhu ら

どこで拾ったかの記録が無い論文は，Xin Zhang ら（2605.02735），You Li ら，Jin Cui らである．

全体では，題を取得した論文が 535 本，abs ページを開いたものが 30 本，本文の PDF を開いたものが 12 本である．

### 言語モデルと一般のニューラルネットの領分

**WebSearch**（各回とも約 10 件の題と抜粋を見た）．

- `auxiliary loss makes property linearly decodable in language model hidden states but model does not use it causally, probe as regularizer fine-tuning` → Yuchi ら
- `training language model with auxiliary probe loss increases decodability but not causal use; intervention; shuffled label control`
- `instilling structure into language model representations auxiliary objective "causally" interventions show representation not used for downstream task syntactic supervision hidden states` → Nandi ら
- `supervised contrastive loss intermediate layer hidden states LLM fine-tuning reasoning type labels problem type task structure representation`
- `training against probes obfuscation language model activation probe loss fine-tuning representation changes RL obfuscation causal` → Gupta & Jenner，Wehner & Fritz
- `concept bottleneck language model does the model actually use the concepts, concept supervision intervention faithfulness, side channel, unused concepts`
- `"interchange intervention training" extension distributed interchange intervention training language model align representation causal variable`
- `auxiliary supervision of world state in transformer hidden states: linearly decodable but causally inert, loss term probing during training board state supervision intervention` → Balogh & Jelasity，Zahorodnii
- `arXiv 2026 representation loss training "readable" but "not used" language model auxiliary objective geometry causal ablation dissociation fine-tuning`
- `joint training linear probe board state loss transformer chess Othello causal role intervention "probe" trained jointly with sequence model`
- `"auxiliary" energy head supervision hidden state probe loss raises decodability but intervention transfer unchanged "causally inert" trained representation`
- `we add a probe loss during training, "encoded but not used" OR "decodable but not used" transformer auxiliary supervision representation ablation no effect 2026 arXiv`
- `LessWrong "two failed pre-registered predictions about when" probe auxiliary loss representation causal`（当たった記事は本文を取り出せず，読めていない）
- `per-layer supervision transformer modularity ablation engineered representation causal use deep supervision language model hidden states auxiliary`
- `dependency parse supervision or semantic role auxiliary loss BERT fine-tuning "causal" intervention injected linguistic structure used by model multi-task` → Glavaš & Vulić
- `latent reasoning supervision of hidden states intermediate steps auxiliary loss ablation shows latent not used by language model causal intervention chain-of-thought latent tokens`
- `joint training auxiliary probe supervision "world state" language model entity tracking hidden state supervised but predictions do not rely intervention "auxiliary loss" decodable causal ICLR 2026 OR NeurIPS 2026` → Belinda Z. Li ら
- `concept-supervised language model hidden layer concept loss "intervention" "not rely" concepts ignored residual bypass large language models concept bottleneck generation leakage 2025 2026`
- `representation regularization during language model training "random labels" OR "shuffled labels" control auxiliary contrastive loss internal layer causal reliance measured` → Ye & Cui
- `manifold geometry loss language model pretraining auxiliary shape internal representations causal steering "geometry" loss ablation 2026 arXiv`
- `deep supervision intermediate layer label probe loss fine-tuning LLM makes downstream layers ignore or reduce reliance on supervised layer; sensitivity; redundancy; bypass`
- `auxiliary board state prediction loss transformer chess OR Othello training improves probe accuracy but not move legality; representation supervised causal patching`
- `"concept bottleneck large language models" OR "causal proxy models" hidden representation trained to localize concept causal effect neural NLP model` → Chung-En Sun ら
- `install features into language model activations with auxiliary loss, does the model use installed features, ablation control, supervised feature dimensions finetuning steering interpretability by design 2026`
- `negative result auxiliary supervision intermediate representation transformer "probe accuracy" increases while behavior unchanged, causal interventions show supervised subspace unused, permuted targets baseline`
- `supervised contrastive loss hidden states language model fine-tuning decoder mid layer then activation patching or ablation to test causal use of contrastive structure`

**arXiv API**（relevance 順，最大 25 件）．括弧の中は総数である．

- `all:"auxiliary loss" AND all:probe AND all:"hidden states" AND all:"language model"`（0）
- `all:"probing loss" AND all:"language model"`（1．題を見る前に処理が止まった）
- `all:"interchange intervention training"`（6） → Jing Huang ら
- `all:"concept bottleneck" AND all:"language model" AND all:leakage`（3）
- `abs:"auxiliary loss" AND abs:probe AND abs:causal`（1） → Andrew Ting Yan Li ら
- 取得に失敗したか，走らせられなかったもの：`all:"gradient routing"`，`abs:"latent adversarial training"`，`abs:"structural probe" AND abs:auxiliary`，`abs:"supervised contrastive" AND abs:"hidden states" AND abs:"language models"`，`abs:decodable AND abs:"auxiliary" AND abs:"causally"`，`abs:"linear probe" AND abs:"jointly" AND abs:"world model" AND abs:transformer`

**被引用**（Semantic Scholar）．括弧の中は，被引用の件数と，題と要旨を正規表現で絞って合った件数である．

- Geiger ら 2022 の IIT（166 → 88．`train\|loss\|regulariz\|supervis\|auxiliary\|instill\|inject`） → Todd ら，Kerce，Cloud ら，Zhengxuan Wu ら（2209.14279）
- Elazar ら（arXiv 版 25 → 3，TACL 版 501 → 60．`auxiliary\|regulari[sz]\|instill\|inject\|training objective\|training loss\|loss term` ほか） → Ji ら，Ji Dai ら
- 絞らずに全件：Liao ら（2），Zahorodnii（1），Balogh & Jelasity（3），Yuchi ら（14） → Hong ら

**Semantic Scholar の一括検索**（題と要旨が対象，新しい順）．括弧の中は，総数と見た件数である．

- `"gradient routing"`（118，40）
- `"latent adversarial training"`（21，21） → Abbas ら
- `"auxiliary loss" +probe +causal +"language model"`（2，2）
- `"probe loss" +"language model"`（1，1）
- `"concept bottleneck" +"language model" +leakage`（5，5）
- `"auxiliary" +decodable +causally +training +representation`（12，12）
- `"auxiliary loss" +"hidden states" +probe +intervention`（0）
- `"interchange intervention training"`（8，8）
- `"structural probe" +(loss \| regularization \| supervision) +"language model"`（1，1）
- `"supervised contrastive" +"intermediate layers" +"language models"`（2，2）
- `"supervised contrastive" +"hidden states" +reasoning`（1，1）
- `"linear probe" +"auxiliary" +"fine-tuning" +"hidden states" +causal`（0）
- `"syntactic" +"auxiliary" +"hidden states" +"language model" +supervision`（0）
- `"geometric supervision" \| "representation supervision" +"language model"`（25，25）
- `"decodability" +("training objective" \| "auxiliary objective") +causal`（34，25）
- `"auxiliary loss" +decodable`（134，25）
- `"auxiliary loss" +"linear probe" +transformer`（1，1） → Bai ら
- `"probing loss"`（96，25）
- `"linear decodability" +(supervision \| loss \| training) +behavior`（34，25）
- `"joint training" +probe +"world model" +transformer`（1，1）
- `"training against" +probes +"language models"`（1，1）
- `"representation misdirection" \| "representation rerouting"`（13，13）
- `"supervised contrastive" +"activation patching"`（0）
- `"contrastive loss" +"hidden states" +"causal" +"language model" +intervention`（0）
- `"shuffled labels" +"auxiliary loss" +representations`（0）
- `"internal representations" +"auxiliary loss" +"causally"`（0）

どこで拾ったかの記録が無い論文は，Casademunt らである．

### 解き方の構造の領分

**WebSearch**（各回 9〜10 件の題と抜粋を見た）．

- `supervised contrastive learning hidden states LLM reasoning type labels intermediate layer solution structure same reasoning pattern positives`
- `functional program supervision GQA auxiliary loss intermediate representation vision-language model contrastive program structure`
- `contrastive learning compositional visual question answering GQA program "same program" OR "reasoning skill" positives representation skill-concept separation` → Whitehead ら
- `auxiliary loss task type labels contrastive LLM hidden states fine-tuning "task-aware" representation clustering causal intervention whether representation is used`
- `LLM fine-tuning contrastive loss on hidden representations problems with same underlying solution method / reasoning structure as positives, math reasoning, arXiv 2025 2026`
- `multimodal large language model contrastive loss reasoning type OR question type labels hidden state alignment visual reasoning structured representation fine-tuning arXiv 2026`
- `"same program" OR "program structure" contrastive positives VQA CLEVR GQA syntactic structure regularization representation systematic generalization "same syntactic" attention`
- `auxiliary loss encourages task vector formation at prescribed layer transformer in-context learning "task vector" loss training` → Yang ら
- `supervised contrastive learning logical reasoning type language model fine-tuning "reasoning type" OR "logical structure" representation auxiliary loss multiple-choice logical reasoning`
- `contrastive learning SQL skeleton structure question representation text-to-SQL encoder auxiliary loss same SQL structure positives`
- `abstraction structural analogy contrastive fine-tuning LLM hidden states problems sharing same structure different surface "structure-aware" representation alignment intermediate layer 2026`
- `supervised contrastive loss VLM hidden state layer "question category" OR "task type" OR "operator" GQA CLEVR fine-tuning probe accuracy answer not improved`
- `"equation" template contrastive learning math word problem BERT representation "same equation" OR "similar equation" positives encoder Findings analogical identification` → Shen ら，Yiyao Li ら
- `contrastive learning code language model programs with same algorithm OR functionality positives hidden representation fine-tuning auxiliary loss generation intermediate layer supervised contrastive`
- `cognitive operation labels supervised contrastive OR classification loss LLM hidden states chain-of-thought step type "reasoning step" representation regularization training`
- `multi-hop question answering language model contrastive OR classification auxiliary loss on hidden states predicting reasoning operators "intermediate layer" program decomposition QDMR supervision representation` → Balesni ら
- `"task representation" OR "task identity" supervised contrastive loss residual stream language model training improves separability but not accuracy, causal use of task representation, 2026 arXiv`
- `LLM representation learning math problems "same solution" OR "same operation" OR "problem type" contrastive auxiliary loss mid-layer hidden states transformer decoder arithmetic reasoning generalization 2025`
- `vision-language model VQA fine-tuning auxiliary contrastive loss grouping questions by functional program / reasoning operation type in hidden layer GQA SmolVLM OR LLaVA OR Qwen2-VL`
- `"contrastive" "operator" OR "reasoning operations" OR "program" supervised hidden state alignment VLM visual reasoning "representation does not" OR "not causally" training adds decodable structure ablation arXiv 2026`
- `skill-aware OR "reasoning skill" contrastive loss multimodal LLM representation fine-tuning question skill labels cluster hidden states mathematical visual reasoning 2026 arXiv`
- `abstract rule labels supervised contrastive auxiliary loss Raven progressive matrices "auxiliary" rule prediction improves representation but hurts accuracy meta-target` → Barrett ら
- `VQA multi-task auxiliary question type prediction loss joint representation transformer "question type" classification auxiliary improves VQA` → Yang Shi ら
- `semantic parsing knowledge base question answering contrastive learning "logical form" structure similar questions representation "same structure" skeleton positive encoder fine-tuning T5` → Shan Wu ら
- `contrastive learning geometry problem solving OR chart QA multimodal "same theorem" OR "same program" OR "solution program" positives representation loss`
- `"task contrastive" OR "task-level contrastive" OR "task-supervised contrastive" in-context learning language model hidden state task representation training loss demonstrations same task positives` → Jiang ら
- `contrastive fine-tuning task vectors intermediate layer LLM cross-entropy plus contrastive loss same task hidden states "task vector" causal patching vision-language model multimodal in-context`
- `auxiliary contrastive loss clusters tasks in hidden states of transformer multi-task training, injected task vector or ablation shows representation used; "task clustering" loss intermediate layer LLM instruction tuning` → Yan ら，Han ら
- `contrastive loss same task pulls hidden states together fine-tuning language model intermediate layer task labels supervised contrastive instruction tasks generalization`
- `visual question answering reasoning program labels contrastive or probing loss vision-language model hidden state "functional program" training auxiliary 2025 2026`
- `latent algorithm OR strategy OR operation supervision auxiliary loss transformer hidden states "intermediate" arithmetic operator labels probing loss does model use it causal intervention`
- ほかに，題を確かめるための照会が 4 本ある．

**OpenAlex**（題・要旨・本文の関連度順）．総数は千余り〜十七万余りで，どれも上位 20〜25 件だけを見た．

- `supervised contrastive loss functional program question answering representation`
- `contrastive learning same solution structure equation template math word problem representation`
- `contrastive learning reasoning pattern labels large language model hidden states`
- `program supervision auxiliary loss visual question answering transformer`
- `task type contrastive learning large language model intermediate layer representation instruction`
- `contrastive learning question type skill visual question answering compositional generalization`
- `logical structure contrastive learning reasoning language model same logical form positives`
- `supervised contrastive reasoning type vision-language model hidden states`
- `contrastive loss reasoning structure graph language model fine-tuning math problems same computational graph`
- `reasoning skill labels contrastive representation LLM fine-tuning`
- `compositional visual question answering same reasoning structure syntax support samples representation consistency`
- `question program contrastive pretraining vision-language compositional`
- `task vector auxiliary loss training transformer representation`
- `logical form contrastive learning semantic parsing compositional generalization encoder representation`
- `auxiliary loss decodable but not causally used representation language model fine-tuning`
- `contrastive learning math reasoning LLM problem structure template positives hidden representation 2025`
- `supervised contrastive learning question reasoning type multi-hop question answering encoder`
- `structure-aware contrastive learning analogical reasoning language model abstract structure` → Małkiński & Mańdziuk
- `auxiliary classification of operators hidden state language model arithmetic reasoning fine-tuning`
- `contrastive loss task vectors fine-tuning in-context learning hidden states same task`
- `task representation compression contrastive fine-tuning language model layer`

**OpenAlex**（題と要旨に限った語句の検索）．括弧の中は総数で，全件の題を見た．この索引は要旨の欠けが多く，Jiang らも最後のクエリに出なかった．少ない件数を，無いことの根拠にはできない．

- `"reasoning structure" AND contrastive AND "language model"`（10）
- `"solution structure" AND contrastive AND reasoning`（5）
- `"contrastive learning" AND "math word problem"`（5） → Qin ら
- `"reasoning pattern" AND contrastive AND "question answering"`（5）
- `"question type" AND contrastive AND "visual question answering"`（11）
- `"supervised contrastive" AND "hidden states" AND "language model"`（1）
- `"supervised contrastive" AND reasoning AND "language models"`（22）
- `"logical structure" AND contrastive AND reasoning AND "language models"`（8） → Bao ら
- `"task type" AND contrastive AND "language model"`（33）
- `"compositional generalization" AND contrastive AND "semantic parsing"`（3）
- `"auxiliary loss" AND program AND "vision-language"`（0）
- `GQA AND contrastive AND compositional`（8）
- `"hidden representations" AND contrastive AND skill AND "language model"`（0）
- `"problem type" AND contrastive AND reasoning`（22）
- `analogical AND contrastive AND structure AND "language model"`（19）
- `"supervised contrastive" AND "visual question answering"`（11）
- `"functional programs" AND "visual question answering" AND representation`（1）
- `"task vector" AND contrastive AND "in-context learning"`（7）

**arXiv API**．括弧の中は総数で，全件を見た．ほかに 14 本のクエリが回数の制限で結果を得られず，上の OpenAlex の語句の検索で代えた．

- `all:"supervised contrastive" AND all:"visual question answering"`（2）
- `all:"program supervision" AND all:"visual question answering"`（0）
- `all:"functional program" AND all:"visual question answering"`（3）
- `abs:"contrastive" AND abs:"reasoning structure" AND abs:"language model"`（5）

**被引用**（OpenAlex．括弧の中は件数と，そのうち索引に要旨の無い件数）．題は全件を見た．初めの四本は，要旨も，索引に在るものを全件見た．

- Kervadec ら 2021（11，4）
- Li ら 2022（69，12） → Liang ら，Shen ら，Yiyao Li ら，Wenqi Zhang ら，Zhenwen Liang ら（MWP-BERT），Ting Lu ら
- Kant ら 2021（37，10）
- Jing ら 2022（48，16） → Chuanhao Li ら
- Liang ら 2022（24） → Runxin Sun ら
- Shen ら 2022（9） → Mingyue Liu ら
- Whitehead ら 2107.09106（42），Yang ら 2025（27），Whitehead ら 2011.13406（14），Balesni ら（50），Małkiński & Mańdziuk（59），Jiang ら（6），"Learning Task Representations from In-Context Learning"（15）
- Liang ら 2022 から後の 9 本は，題と，語の照合に当たった要旨だけを見た．

どこで拾ったかの記録が無い論文は，Whitehead ら（2011.13406），Le-Ngo ら，Dharur らである．

program でモジュールを組み立てる研究（neural module networks など）は，表現への損失ではないので範囲の外に置いた．Kervadec らの被引用に在った境界の例は，arXiv:2303.15006 と arXiv:2310.15585 である．

### 後からの書き換えの領分

**WebSearch**（各回 10 件を見た）．系統ごとの代表の論文を，名指しで探した．

- `activation addition steering language models without optimization Turner arXiv` → Turner ら
- `inference-time intervention eliciting truthful answers from a language model; contrastive activation addition Llama 2 arXiv` → Kenneth Li ら
- `ReFT representation finetuning for language models arXiv` → Zhengxuan Wu ら（ReFT）
- `locating and editing factual associations in GPT ROME; mass-editing memory in a transformer MEMIT arXiv` → Meng ら（2202.05262，2210.07229）
- `Null It Out guarding protected attributes by iterative nullspace projection ACL 2020` → Ravfogel ら
- `sparse autoencoder feature steering language model clamping features Scaling Monosemanticity` → Templeton ら
- `latent space steering reduce hallucination large vision-language models inference arXiv` → Sheng Liu ら
- `Refusal in language models is mediated by a single direction Arditi arXiv` → Arditi ら
- `evaluation of steering vectors reliability generalization; steering does not outperform prompting finetuning benchmark AxBench` → Zhengxuan Wu ら（AxBench）
- `Analyzing the Generalization and Reliability of Steering Vectors, Tan, NeurIPS 2024` → Tan ら
- `Steering Llama 2 via Contrastive Activation Addition Rimsky ACL 2024`
- `Representation Engineering: A Top-Down Approach to AI Transparency Zou arXiv 2310.01405`
- `"The Hidden Life of Tokens" reducing hallucination of large vision-language models via visual information steering` → Zhuowei Li ら
- `multimodal large language models inference-time activation steering mitigate hallucination first method 2024 "steering vector" LVLM`
- `Extracting Latent Steering Vectors from Pretrained Language Models Subramani Findings ACL 2022` → Subramani ら
- ほかに，掲載先のページを探すための照会が 3 本ある．

調べたが代表にしなかったものは，Panickssery ら "Steering Llama 2 via Contrastive Activation Addition"（ACL 2024，arXiv:2312.06681）と，Zou ら "Representation Engineering: A Top-Down Approach to AI Transparency"（arXiv:2310.01405）である．

### 見つけたが，読んでいない候補

arXiv の番号だけを控える．内容は確かめていない．

- VLM・行動モデルでの学習時の表現損失：arXiv:2607.02909，2603.00431，2612.03034，2605.08802，2603.00412，2610.09695，2612.21677，2602.17951，2510.12276（Spatial Forcing），2410.09575（Ross），2512.06281，2602.04476，2610.02091，2506.01946，2510.01711
- 言語モデルでの学習時の表現損失：arXiv:2403.03218（RMU），2407.15549（latent adversarial training），2403.05030，2605.19908，2603.17305，2508.15868
- 損失を足さない，読み取りと因果の食い違い：arXiv:2609.01048，2604.22128，2605.22488，2612.28565，2612.46242，2607.16094
- テキストの latent の推論の因果分析：arXiv:2602.08783，2512.21711，2611.31015

## 確認

**2027-01-01．** 範囲と検索語を決めて探し，A1・A2・B の 2027-01-01 の分，D の Bailey らと Lingfang Li らの追記，E，F を加えた．探索と読みは四つの領分に分けてエージェントに任せ，書誌と逐語引用は，エージェントが arXiv の abs ページか公式の書誌ページと，保存した本文で照合した．

- **読み直したもの**：arXiv の abs ページ 33 本（A1・A2・B・D に 2027-01-01 に加えたか書き直した arXiv の論文の全部と，F の 4 本）で，題・全著者と順・日付・Comments が記述と一致した．E3 の 15 本の筆頭著者と題は，arXiv の abs ページと Crossref で確かめた．本文は，Chen ら（表I の値と §V-C の文），Brady ら（表8 と §5.2 の文），Whitehead ら（§4.2 の正例の取り方），Balogh & Jelasity（要旨・§4.2・§5.2・§6 の文），Liao ら v2（題と著者，§7.1 の二文），Todd ら（§3.2・§3.3 の文と付録の値），Ye & Cui（§1 の文），Jiang ら（§6 と付録 H の損失・層・測り方）の該当箇所を確かめた．Andrew Ting Yan Li ら（§III〜§V）と Balesni ら（補助損失の段落）は，この確認で初めて読んだ．
- **否定の記述を全文で確かめたもの**：A1・A2・B に 2027-01-01 に加えたか書き直した 28 本で，「見当たらなかった」と書いた事柄（介入，標的やラベルを無作為にした群，射影 head など）を，付録を含む全文の語の検索で確かめ直した．読んだ節の外に在った事柄を，Chen ら，Xin Zhang ら，Vompa ら，Rong Li ら，Ji ら，Liao ら v2，Balesni ら，Yang ら，Todd らの行に書き足した．
- **2026-11-13 の記述から直した点**：Liao & Cao は 2026-12-28 に v2 へ差し替わり，題・著者・主張が変わっていたので，v2 の内容を主にして書き直した．Wang & Gao，Bailey ら，Lingfang Li ら（2609.21113）は，本文を読んで書き足した．これで，2026-11-13 に abs だけだった 14 本のうち 3 本（Liao ら，Wang & Gao，Lingfang Li ら）の本文を読み，残る 11 本（C 節）は読んでいない．「前例は見つからなかった」の一覧は，見つかった前例（Balogh & Jelasity，Jiang ら，Chen ら，Brady ら）に照らして，要素の組み合わせに狭めた．
- **確かめていないもの**：読み直した箇所のほかの数値と引用（エージェントの照合による）．E 節の本文．Qin らの本文（解の型をラベルにした supervised contrastive learning で，言語モデルの側の前例としてどこまで近いかを決めるには本文が要る）．Ji Dai ら（2612.05179）の本文（誤って組にした整合の条件を持つ）．Zhengfeiyang Zhang ら（2611.29483）の対照群．Jiang らの本会議での採否と，"20%" が割合か点差か．Balogh & Jelasity の表3（補助損失の有無で値が変わるが，表題と本文の説明が合わず，読み方を決められない）．掲載先の多くは abs の Comments による．

**2026-11-13．** A〜D 節のうち当時の 21 本について，arXiv の abs ページ（19 本．題・全著者と順・版の履歴・Comments と Journal-ref）と公式の書誌ページ（Havasi らは proceedings.neurips.cc，Kant らと Jing らは openaccess.thecvf.com，Nihal Jain らは aclanthology.org）を取得し，書誌と一文ごとの内容を照合した．21 本とも実在し，書誌は下書きと一致した．数値（12.1%，33.3%，約 12%，ρ = 0.10，77%，0%，66.31 → 66.98，100% → 0%，90%）と逐語引用は原文と一致した．下書き（2026-10-11 作成）から直した主な点：Mahinpei らの「概念に教師をかけた場合も含め」（戻せる原文が無い）を原文の言い方に，Liao & Cao の「動かない」を「ほぼ変わらない」に，Kant らの正例の定義に質問の言い換えと重みを足し，Zou らの第10層・第20層が言語モデルの実験の設定であること（マルチモーダルは第16層）を明記し，Nihal Jain らの arXiv の最新版を v2 と確かめ，C 節の「性質を学習で足してはいない」という一括の言い切りを外した．「既に報告されていること」の表は，照合済みの各要約に照らして書き直した（下書きの一覧は，Geiger ら 2022 の IIT の 93.93% を入れ替え介入の値のように書いていたが，これは振る舞いの test の値で，入れ替え介入の test は 94.85% である）．発表と執筆への含意の節は，判断であって文献の事実ではないので取り込んでいない．**読めていないもの**：「abs のみ」の 14 本の本文．Kant らの要旨が書く 0.78% がどの分割の値か．Zou らの掲載先．下書きの探索そのもの（やり直していない）．
