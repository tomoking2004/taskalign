# taskalign

修士研究「視覚言語モデルにおけるタスク類似性に基づく内部表現整合学習に関する検討」の実装である．

GQA の各質問には functional program が付いている．その演算子の列（例 `select > relate > query`）をタスク署名と呼び，署名が一致する質問の中間層の表現を supervised contrastive loss で近づける．これが内部表現整合で，言語モデルの損失に補助項として足す．学習は次の三つの群で行い，違うのは整合の有無とラベルの意味だけである．

- baseline：整合を掛けない．
- proposal：署名をラベルにして整合する．
- ablation：同じ損失を，ラベルをバッチの中で並べ替えて掛ける．

この README は，コードの動かし方と，結果の読み方を扱う．研究の問いと結果は `docs/` にあり，本文の § はその節番号を指す．

| 在処 | 中身 |
| --- | --- |
| [docs/](docs/README.md) | 研究文書．問い，手法，結果，限界と，主結果の後の測定．書き方の原則は [docs/principles.md](docs/principles.md) |
| [.ledger/](.ledger/) | 決定，主張してよい範囲，未決の問い，残した測定の順序 |
| [references/](references/README.md) | 論文の要約．1本につき1ファイル |
| [papers/](papers/) | 学会予稿と修士論文の原稿．組版の決まりは [papers/principles.md](papers/principles.md) |
| [presentations/](presentations/) | ゼミと学会の発表資料．どれも作った時点の記録である．作り方は [presentations/principles.md](presentations/principles.md) |
| [snapshots/](snapshots/) | 学習した run の記録．重みは含まない |
| [analyses/](analyses/) | run を測った結果．`docs/` の数値の出どころ |
| [CLAUDE.md](CLAUDE.md) | このリポジトリでの作業の仕方 |

## 準備

### 環境

PyTorch は GPU の世代ごとに配布元の index が違うので，先に入れる．

```bash
conda create -n taskalign -c conda-forge python=3.12 && conda activate taskalign
conda env config vars set PYTHONDONTWRITEBYTECODE=1 && conda activate taskalign   # __pycache__ を作らない
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install -e .
```

`pip install -e .` を済ませると，`scripts/` のスクリプトは，どの作業ディレクトリからでも動く．次の二つは，要るときに足す．

- lint：`pip install ruff` で入れ，`ruff check taskalign scripts` を走らせる．
- ポスターの更新（`update_poster.py`）：`pip install -e .[poster]` で lxml を入れる．

学習ループの [train4all](https://github.com/tomoking2004/train4all) は，`pyproject.toml` でリリースタグに固定してある．`main` を追うと，出力の形が実験の途中で変わりうるからである．

### flash-attn

flash-attn は任意で，Linux でだけ使える．無ければ，GPU のある機では PyTorch の SDPA で動く．主結果の run は flash-attn 2.8.3.post1，2026-11-25 以降の run は 2.8.3.post2 で学習したので，学習を足す機には入れる．`probe_dependence_map.py reported --prompts 8` の出力の値は，SDPA と flash-attn とで 0.001 以内で一致した．

配布されている wheel が無ければ，ソースからビルドする．Ubuntu 26.04 と RTX 5090 の機では，次の三つが要った．

- torch を 2.13.0 に留める．flash-attn 2.8.3.post2 は C++17 でビルドするが，torch 2.15.0 のヘッダは C++20 を求める．「環境」の3行目は，次に替える：`pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu132`
- CUDA のコンパイラを conda-forge だけから入れる．`--override-channels` を外すと既定のチャンネルが混ざり，conda が環境から python と pip を取り除く．
- ヘッダの場所を教える．conda-forge の `cuda-toolkit` はヘッダを `targets/x86_64-linux/` の下に置くので，`CUDA_HOME` だけでは `cuda_runtime.h` が見つからない．

```bash
conda install -c conda-forge --override-channels cuda-toolkit=13.2
export CUDA_HOME=$CONDA_PREFIX
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib
export FLASH_ATTN_CUDA_ARCHS=120 MAX_JOBS=4 NVCC_THREADS=2   # 120 は RTX 50 系．並列数は RAM 32GB で通った値
pip install ninja
pip install flash-attn --no-build-isolation                 # 十数分かかる
```

### データと重み

データセットは [GQA 公式](https://cs.stanford.edu/people/dorarad/gqa/download.html) から取り，作業領域の `datasets/gqa/` に置く．

| 置くもの | 使い道 |
| --- | --- |
| `images/` | 質問の画像．画像が在る質問だけを読む |
| `questions/` の `train_balanced_questions.json`・`val_balanced_questions.json`・`testdev_balanced_questions.json` | 学習，検証，報告に使う質問 |
| `eval/` | 公式評価器の原本．`taskalign/data/_gqa_eval.py` に加えた変更を，原本との差分で確かめるときに要る |

`train_balanced_questions.json` は約 813MB あり，これを読むスクリプトは立ち上がりに数分かかる．SmolVLM-500M の重み（約1GB）は，最初に使うときに Hugging Face から `~/.cache/huggingface/` に落ちる．

### パスの起点

ファイルの在処は，[taskalign/config.py](taskalign/config.py) の `cfg` が二つの起点から決める．

- リポジトリ（`cfg.repo_root`）：コード，文書，`snapshots/`，`analyses/`．版管理に載せるものを置く．
- 作業領域（`cfg.work_root`．`~/TMU/Master/study/taskalign`）：`datasets/` と `runs/`．大きくて，版管理にも同期フォルダにも置けないものを置く．

次の環境変数で，この決め方を変える．

| 環境変数 | 働き |
| --- | --- |
| `TASKALIGN_RUNS_ROOT` | 学習済みの重みを，まずこの場所から探す（「重みの在処」） |
| `TASKALIGN_CHECKOUT` | `snapshots/` と `analyses/` を，この作業ツリーのものにする．`run_plan.sh` が立てる |
| `TASKALIGN_DEBUG=1` | 試走の run（`*_debug`）だけを読み，結果を `analyses/debug/` に書く．`--debug` を付けた `sweep.py` と `run_plan.sh` が立てる |

## 走らせる

モデルが読み込めて受け答えするかは，`python scripts/generate.py` で確かめる．画像を1枚ネットワークから取り，その説明を出力する．

### 学習

学習には GPU が要る．RTX 5090 で，1 run に評価まで含めて約3時間かかり，GPU のメモリを約12GiB 使う．数日かかる学習は，「長いジョブを走らせる」の手順で始める．

```bash
python scripts/train.py               # 3群を，冒頭の SEEDS の乱数種で学習する
python scripts/sweep.py <設定>        # 報告した実験が固定した設定を，一つだけ変えて学習する
python scripts/sweep.py <設定> --debug   # 数分の試走
```

`train.py` の `SEEDS` は 45・46（§8.1）で，主結果は 42・43・44 で学習した．`sweep.py` は次の設定を受ける．

| 設定 | 変えるもの | 学習する run | 先に要るもの |
| --- | --- | --- | --- |
| `strength` | 整合の強さ 0.03／0.3／1.0（§8.4） | proposal，乱数種 42 | |
| `layer` | 整合する層．第8層と第24層（§A.5） | proposal，乱数種 42 | |
| `position` | 整合する位置（§8.5 第2歩） | proposal と ablation，乱数種 42–44 | `probe_dependence_map.py reported` |
| `direction` | 整合を，答えを動かす方向に限る（§8.5 第3歩） | baseline，限らない proposal，限った proposal と ablation．乱数種 42–46 | |
| `retake` | 変えない．`direction` と合わせて3群を取り直す（§8.7） | ablation，乱数種 42–46 | |
| `track` | 答えを動かす方向を，学習の途中で求め直す（§8.5 第4歩） | 3群，乱数種 42–46 | |
| `limit` | 言語側の部品を残す割合 100／75／50／25／12.5%（§8.6） | baseline，乱数種 42 | `rank_components.py` |
| `compress` | 部品を50%残したモデルと，削らないモデル（§8.6） | 残した側の3群と，削らない側の baseline と proposal．乱数種 42–44 | `rank_components.py` |

`position` は，比べる baseline を学習しない．§8.5 第2歩は baseline ごと学習し直すと決めてあるので，`position` をこのまま走らせて続きとすることはできない．

`sweep.py` は，済んだ run を飛ばして残りだけを学習する．したがって，途中で止まっても同じコマンドで続きから始まる．run ごとに別のプロセスで学習するのは，ホストのメモリを次の run へ持ち越さないためである．`train.py` は飛ばさず，`SEEDS` の全部を学習する．

どちらも，run の設定は [taskalign/training/run.py](taskalign/training/run.py) の `Settings` が持ち，既定値は報告した実験の値である．試走は，`train.py` では冒頭の `DEBUG = True`，`sweep.py` では `--debug` で行う．乱数種が同じ run は，初期化もバッチの並びも同じになるので，群の差を乱数種ごとに対にして読める．

### 分析

分析の21本は，それぞれ自分と同じ名前の JSON を `analyses/` に書く．`probe_signature.py` なら `analyses/probe-signature.json` である．`probe_drift.py` と `rank_components.py` は，同じ名前の `.pt` も書く．

`docs/` の数値には，どれもそれを出すスクリプトがある．新しい数値は，何を問うかで次の五つから場所を選び，そこに関数を足して出す．下の表では，次の二つの語を使う．

- 相対感度：答えが，ある位置の表現にどれだけ頼るかを表す量（§A.4）．
- 表の行：結果の読みを前もって書いた `docs/` の表のうち，結果が当てはまる行．

#### データを問う

`audit_dataset.py` が，分割の排他性，署名の分布，対を組めない問，含意対と署名の一致，答えの語彙，演算子の名が質問文に現れる率を出す（§3.1・§4.1・§7・§8.5・§A.4）．学習した run は要らない．要るのは GQA の質問ファイルと画像のフォルダ，それに事前学習のモデルの出力層である．

#### run の記録を問う

`snapshots/` と `analyses/` だけを読むので，どの機でも走る．後の五つは，隣に書いた測定の結果が先に要る．

| スクリプト | 出すもの | 先に要る測定 |
| --- | --- | --- |
| `summarize_runs.py` | 表現の幾何，損失，正解率，実行時間と，群の差の区間（§4.1・§4.4・§5.2） | |
| `summarize_relocation.py` | 掛ける位置を変えた整合の，表の行（§8.5 第2歩） | `probe_dependence_map.py reported` と `position` |
| `summarize_direction.py` | 方向を限った整合の，表の行（§8.5 第3歩） | `probe_direction.py` |
| `summarize_tracking.py` | 方向を追う整合の，三つの読み（§8.5 第4歩） | `probe_tracking.py` |
| `summarize_pruning.py` | 削ったモデルでの整合の，表の行（§8.6） | `probe_pruning.py` |
| `normalize_drift.py` | 加工による動きを，別の比の作り方で読み直した値（§A.6） | `probe_drift.py` |

`summarize_relocation.py` は実装してあり，未実行である．比べる baseline には報告した実験のものを読むので，§8.5 第2歩に使う前に，同じジョブで baseline を学習し，その相対感度を測り，ここで読む実装が要る．

#### 保存した表現と予測を問う

`snapshots/` のほかに GQA の質問ファイルを読む．GPU は要らない．

| スクリプト | 出すもの |
| --- | --- |
| `probe_signature.py` | 署名を線形に読み取れる精度と，二つの対照（§5.1・§A.1） |
| `probe_operators.py` | 当てはめ側に無い署名の，演算子の組を読み取れる精度（§A.2） |
| `stratify_by_frequency.py` | 正解率を，学習での署名の頻度で分けた値（§A.3） |
| `summarize_sweep.py` | 強さと層を振った点ごとの，読み取り精度，正解率，相対感度（§8.4・§A.5） |
| `probe_bypass.py` | 署名が，出力層の読む方向に載っているか（§A.4 第1段）．学習済みの重みも要る |

#### 学習済みの重みでモデルを動かして問う

GPU，学習済みの重み，GQA の質問ファイルと画像が要る．重みの在る場所は「重みの在処」にある．

| スクリプト | 出すもの |
| --- | --- |
| `probe_bypass_pullback.py` | 出力層の読む方向を第16層へ引き戻し，そこに署名が載っているか（§A.4 第2段） |
| `probe_dependence.py` | 第16層の末尾の相対感度（§5.3・§A.4 第3段） |
| `probe_dependence_map.py <組>` | 全層・全位置の相対感度（§8.5 第1歩）．`reported` は，次に整合を掛ける位置も選ぶ．ほかの組は `layer`・`strength`・`position` |
| `probe_direction.py` | 方向を限った run の相対感度と，学習による部分空間の動き（§8.5 第3歩） |
| `probe_tracking.py` | 方向を追った run と固定した run の相対感度と，学習後の部分空間（§8.5 第4歩） |
| `probe_shares.py` | 部品を残す割合ごとの，baseline の正解率と相対感度（§8.6） |
| `probe_pruning.py` | 削ったモデルと削らないモデルの run の相対感度（§8.6） |
| `probe_drift.py` | 画像を加工したときの表現の動きと，答えの変化（§8.1・§A.6） |

重みが足りなければ，測り始める前に，足りないファイルの場所を表示して止まる．数分の試走は，`probe_dependence_map.py` では `--prompts 8`，`probe_drift.py` では冒頭の `LIMIT = 64` で行う．どちらの試走も，結果をファイルに書かない．`probe_drift.py` は1 run に約32分かかり，同じ条件で測ってある run は，試走でも測らない．

#### 事前学習のモデルを問う

`rank_components.py` が，言語側の注意ヘッドと MLP のニューロンの重要度を，学習用の 1,024 問で測る（§8.6）．GPU と GQA が要り，学習した run は要らない．

#### どの run を読むか

主結果の run は，[taskalign/analysis/experiment.py](taskalign/analysis/experiment.py) の `TIMESTAMP` と `SEEDS` が決める．§8.1 で足した乱数種 45・46 の run は `ADDED_TIMESTAMP` が指し，`probe_drift.py` と `normalize_drift.py` だけが読む．`sweep.py` が学習した run は，分析が名前から見つけるので，timestamp を書き写さなくてよい．

次の9本は，引数 `retake` を付けると，乱数種 42–46 で取り直した3群を読み，`analyses/retake/` に書く（§8.7）．

- `summarize_runs.py`，`probe_signature.py`，`probe_operators.py`，`stratify_by_frequency.py`
- `probe_bypass.py`，`probe_bypass_pullback.py`，`probe_dependence.py`
- `probe_drift.py`，`normalize_drift.py`

### 資料と検査

次の三つは torch を使わない．

| スクリプト | すること |
| --- | --- |
| `update_poster.py` | `analyses/probe-drift.json` の値と読みを，学会のポスターの 3.3 節に書く |
| `update_progress.py` | `analyses/` の結果から，2026-11-27 の進捗報告を組む |
| `check_tidy.py` | `tmp/` の中身と `__pycache__` を，CLAUDE.md の決まりに照らす．外れがあれば表示し，終了コード 1 を返す |

## 長いジョブを走らせる

数日かかる学習と分析は，[scripts/run_plan.sh](scripts/run_plan.sh) が段に分けて続けて走らせる．ジョブは，始めた commit に固定した git worktree のコードで動き，結果を main の作業ツリーに書く．走行中に push されたコードを，走っているジョブに混ぜないためである．

段は終わるたびに，`analyses/` の結果と済んだ run の `snapshots/` を commit し，`git pull --rebase` してから push する．commit の `Code:` の行に，走らせたコードの hash が残る．別の機では，`git pull` すれば結果が揃う．

### 段

| 段 | すること | 学習の開始から記録までの実時間（RTX 5090） |
| --- | --- | --- |
| `check` | コードの読み込み元，GQA，リモート，ディスクの空き（180GB 以上）を確かめる | 数秒 |
| `limit` | `rank_components.py` → `sweep.py limit` → `probe_shares.py` | 約16時間 |
| `compress` | `sweep.py compress` → `probe_pruning.py` → `summarize_pruning.py` | 約41時間 |
| `track` | `sweep.py track` → `probe_tracking.py` → `summarize_tracking.py`．始めに，比べる §8.5 第3歩の重みが在るかを確かめる | 約49時間 |
| `direction` | `sweep.py direction` → `probe_direction.py` → `summarize_direction.py` | 約63時間 |
| `retake` | `sweep.py retake` → 引数 `retake` を取る分析9本 | 約28時間 |

段を名指さなければ，`check` と `compress` を走らせる．どの段も走らせ終えてあり，同じコードで測り直せるように残してある．済んだ run は学習し直さないので，名指した段は測定だけをやり直す．`limit` は，重要度のファイルが在れば，それも測り直さない．

ディスクは，1 run が checkpoint を二つ残すので約12GB 使う．`check` が求める 180GB は，`compress` の13 run（約156GB）に合わせた値である．

次の測定は段に無いので，手で順に走らせる．

| 測定 | 順 | 実時間（RTX 5090） |
| --- | --- | --- |
| 頑健性に乱数種を足す（§8.1） | `train.py` → `probe_drift.py` → `normalize_drift.py` → `update_poster.py` | 学習に約17時間半，測定に約3時間 |
| 相対感度のマップ（§8.5 第1歩） | `probe_dependence_map.py reported` → `probe_dependence_map.py layer` | |
| 整合の強さ（§8.4） | `sweep.py strength` → `probe_dependence_map.py strength` → `summarize_sweep.py` | 学習に約9時間 |

`train.py` は，始めに timestamp を表示する．乱数種 45・46 の run を測るときは，それを `analysis/experiment.py` の `ADDED_TIMESTAMP` に入れてから `probe_drift.py` を走らせる．

### 始める

研究室機の main の作業ツリーで `git pull --rebase` を済ませ，次を一つのシェルで上から順に打つ．

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate taskalign
cd ~/TMU/Master/study/taskalign
export PYTORCH_CUDA_ALLOC_CONF=             # NVIDIA の版の食い違いの回避（下記）
COMMIT=<試走を通した commit の hash>
export JOB=$(cd .. && pwd)/taskalign-job-$COMMIT
git worktree add --detach "$JOB" "$COMMIT"
export NAME=run-plan-$(date +%Y%m%d-%H%M%S)
mkdir -p logs
nohup systemd-run --user --scope --quiet --unit="$NAME" sh -c 'bash "$JOB"/scripts/run_plan.sh > logs/"$NAME".log 2>&1; echo "ops-exit=$?" >> logs/"$NAME".log' > /dev/null 2>&1 & echo $! > logs/$NAME.pid
```

- 段は，`run_plan.sh direction` のように，`run_plan.sh` の後に並べて名指す．
- シェルを分けない．後の行は，前の行で有効にした conda 環境と変数に頼る．
- 行どうしを `&&` で繋がない．末尾の `&` で列の全体が子のシェルに入り，`NAME` が手元に残らなくなる．
- `systemd-run --user --scope` は，Remote Control の見張り役を止めたとき，その設定（`KillMode`）によらずジョブを残すための備えである（CLAUDE.md）．service でなく scope にするのは，conda の PATH と作業ディレクトリを引き継ぐためである．

研究室機では，NVIDIA のライブラリ（595.112）とカーネルモジュール（595.99）の版が食い違っている．このあいだは `nvidia-smi` が使えない．`train.py` と `sweep.py` も，既定の `expandable_segments:True` のままでは，GPU を使い始める所で落ちる．上のブロックは，`PYTORCH_CUDA_ALLOC_CONF` を空にしてこれを避けている．再起動して `nvidia-smi` が動くようになったら，その行を外す．

### 確かめる

始める前に，GPU が空いているかを見る．次が何も出さなければ，学習や分析のプロセスは無い．

```bash
ps -eo user,pid,etime,args | grep -E '[p]ython.*(sweep|train|probe_|summarize_)'
```

始めて数秒おいたら，ジョブが自分の scope に入ったかを見る．`…/app.slice/run-plan-<時刻>.scope` と出ればよい．

```bash
cd ~/TMU/Master/study/taskalign
cat /proc/$(cat "$(ls -t logs/run-plan-*.pid | head -1)")/cgroup
```

ログは main の `logs/<NAME>.log` にある．冒頭の `━━` の行に，走らせたコードの hash と worktree が出る．終わると，末尾に終了コードが `ops-exit=` として付く．

`run_plan.sh` は，次のとき，何も走らせずに理由を表示して止まる．

- main の作業ツリーから，`check` 以外の段を始めた．
- worktree に，commit していない変更がある（試走では許す）．
- main の作業ツリーが，rebase の途中である．

### 見張る

Claude Code に見張らせるなら，次のループを Bash の背景実行で走らせる．出来事があると数行を出して終わり，Claude Code に知らせが届く．

```bash
log=logs/<名前>.log; pid=$(cat logs/<名前>.pid); seen=0
while :; do
    kill -0 "$pid" 2>/dev/null; alive=$?
    lines=$(wc -l < "$log")
    sed -n "$((seen + 1)),${lines}p" "$log" | grep -E "<区切りの語>|ops-exit=|Traceback|Error|Exception|Killed|OOM|Segmentation fault|Fatal" && { echo "seen=$lines"; exit 0; }
    [ "$alive" -eq 0 ] || { echo "gone"; exit 0; }
    [ -z "$(find "$log" -mmin +<沈黙の上限（分）>)" ] || { echo "silent"; echo "seen=$seen"; exit 0; }
    sleep 30
done
```

- `ops-exit=` か `gone`（終了コードを残さずに消えた）が出るまで，返るたびに，`seen` を出た値に替えて走らせ直す．
- `<区切りの語>` には，段や run の終わりのように，多くても数分に1回だけ出る語を入れる．
- `silent`（ログが動かない）で返ったら，プロセスの様子を見て，生きていれば上限を延ばす．
- 背景実行は，`timeout` を付けなければ30分で，最大の 7,200,000 を付けても2時間で切られる（2026-12 の記録）．切られたら，同じ `seen` で走らせ直す．
- Remote Control が繋ぎ直した後は，ループが消えている．ログの末尾とプロセスを見てから，走らせ直す．

### 試走する

本走の前に，切り詰めたデータで段を端から端まで通す．機体の確かめだけなら，main の作業ツリーからでも `bash scripts/run_plan.sh check` で走る．

1. 「始める」のブロックの `COMMIT` を，試す commit にする．`run_plan.sh` を `run_plan.sh --debug <段>` に替え，`NAME` の末尾に `-debug` を足す．
2. commit していないコードを試すなら，`git worktree add` の行までを先に打ち，worktree に差分を写してから，ブロックを初めから打ち直す．
3. 終わったら，`runs/` と `snapshots/` の `*_debug` と，`analyses/debug/` をごみ箱へ送る．重みは試走でも1 run に約12GB あるので，空きが足りなければ，ごみ箱からも消す．

試走は，乱数種の先頭二つ（`limit` は 42 だけ）で学習し，commit も push もしない．`compress` を試すときは，`limit compress` と並べて名指す．削る部品を，`limit` の試走が測る重要度から決めるからである．`track` の試走は，学習しない群として，§8.5 第3歩の本走の run を読む．

### 再開と片づけ

止まったジョブは，「始める」のブロックを同じ `COMMIT` で打ち直せば，続きから走る．`git worktree add` は worktree が在ると断るが，残りの行はそのまま走る．

再開では，`check` が空きの不足で止まることがある．`check` は，済んだ run の分まで空きを求めるからである．残りの run の分（1 run に約12GB）が空いていれば，`compress` を名指して始めると，`check` を通らない．

終わったら，main の作業ツリーで `git worktree remove ../taskalign-job-<commit の hash>` を打つ．重みは `runs/` に残る．

新しいジョブは，`run_plan.sh` に段を足して作る．Claude Code に本走を任せるプロンプトは，commit `582f478` の README の「次の一手を走らせる」にあるものを土台にする．そこにあるスキルの名と `.claude/context.md` は，いまの手順では使わない．スキルの名は，始め方・見張り方なら本節と CLAUDE.md の「コミットと長い実行」に，`.claude/context.md` は [docs/](docs/README.md) に読み替える．

## 結果を読む

### run が残すもの

run は `runs/<timestamp>_<variant>_<群>_seed<乱数種>/` に落ちる．`train.py` の run には `<variant>` が無く，試走の run は末尾に `_debug` が付く．一度の起動で学習した run は，同じ timestamp を持つ．

| ファイル | 中身 |
| --- | --- |
| `config.json` | trainer に渡した引数．train4all の引数は，既定から変えたものだけが載る |
| `log.txt` | 実行の記録．冒頭に，機体とライブラリの版が載る |
| `metrics/eval.json` | run の素性（群，乱数種，整合の設定）と，testdev の全指標 |
| `metrics/predictions.json` | 公式形式の予測．公式の評価器で採点し直せる |
| `metrics/representations.pt` | testdev の表現 `(N, L, H)` と，層，位置，署名，質問 ID |
| `metrics/subspace.pt` | 方向を限った run だけが持つ．整合を閉じ込めた基底と，その出どころ |
| `metrics/tracked_subspaces.pt` | `track` の run だけが持つ．学習の途中で求めた基底と，求めたステップ，前回との近さ，掛かった秒数 |
| `metrics/epoch_metrics.json`・`metrics/step_metrics.json`・`plots/` | 学習中の指標の推移と，それを描いた図 |
| `dashboard.html`・`dashboard_data.json` | 学習中の表示．学習が始まるとブラウザで開く．Claude Code から始めた run では開かない |
| `checkpoints/best.pth`・`checkpoints/latest.pth` | 検証の正解率が最良のエポックと，最後のエポックの重み．分析は `best.pth` を読む |

`checkpoints/` を除いた写しが，エポックの終わりと最終評価の後に，`snapshots/` の同じ名の下へ落ちる．

run の再現に要る情報は，三か所に分かれる．

- 実験を決める引数は，`config.json` にある．
- モデル，整合した層，attention の実装，データの件数の設定は，`best.pth` の `extras` にある．
- 機体とライブラリの版は，`log.txt` の冒頭にある．

重みの精度のようにソースが決めるものは，どこにも記録しない．記録の形は，学習したコードの版によって一部違う．たとえば 2026-11-05 までの run の `eval.json` には，整合した層と位置が載っていない．

### snapshots のバッチ

`snapshots/` は約4.8GB で，timestamp ごとに12のバッチがある．要らない機では，`git sparse-checkout` で作業ツリーから外せる．variant の欄が空の run は，名前に variant を持たない．

| timestamp | variant | run | 何の実験か |
| --- | --- | --- | --- |
| `20260714-033208` | | 3群，乱数種は1つ | 前期公開（2026-07-24）の資料の裏付け |
| `20260727-002344` | | 3群 × 42–44 | 主結果と同じ実験を，旧版のコードで走らせたもの |
| `20260829-134859` | | 3群 × 42–44 | 主結果（§5） |
| `20260830-223056` | `layer8`・`layer24` | proposal × 42 | 層を変えた試走（§A.5） |
| `20261105-162351` | | 3群 × 45・46 | 頑健性の測定に足した乱数種（§8.1） |
| `20261125-193824` | `lambda0.03`・`lambda0.3`・`lambda1.0` | proposal × 42 | 整合の強さ（§8.4） |
| `20261126-051822` | `relocated` | proposal × 42 | 6位置への整合（§8.5 第2歩）．学習し直すので，値は使わない |
| `20261204-201824` | `retake` | baseline と proposal × 42–46 | 主結果の取り直し（§8.7）．§8.5 第3歩でも比べる |
| `20261204-201824` | `direction` | proposal と ablation × 42–46 | 方向を限った整合（§8.5 第3歩） |
| `20261207-110121` | `retake` | ablation × 42–46 | 主結果の取り直し（§8.7） |
| `20261214-172129` | `tracked` | 3群 × 42–46 | 方向を追う整合（§8.5 第4歩） |
| `20261222-151737` | `kept100`・`kept75`・`kept50`・`kept25`・`kept12.5` | baseline × 42 | 部品を残す割合（§8.6） |
| `20261224-011505` | `kept100` | baseline × 43・44，proposal × 42–44 | 削らないモデルでの整合（§8.6） |
| `20261224-011505` | `kept50` | baseline × 43・44，proposal と ablation × 42–44 | 半分に削ったモデルでの整合（§8.6） |

- 初めの二つのバッチは，主結果とは別の実行なので，値が `docs/` と一致しない．
- §8.6 の baseline × 42 は，`20261222-151737` の `kept100` と `kept50` を使う．
- variant，群，乱数種が同じ run が二つ済んでいると，分析は止まる．`relocated` を学習し直すときは，先に `20261126-051822` の snapshot を退ける．在るままだと，`sweep.py` がこの run を済んだものとして飛ばす．
- 6位置に掛けた run の `representations.pt` は約290MB で，GitHub が1ファイルに許す 100MB を超える．このファイルは git に載せず，実行機にだけ置く．
- 2026-08-30 までの run は，名前と `log.txt` の時刻が実際より先を指す．実行機の時計が進んでいたためで，修理したときの記録では約9時間である．

### 重みの在処

重みは git に載らず，学習した研究室機の `runs/` にだけある．重みを読む分析は，その機で走らせるか，`runs/` の写しを持ってくる．分析は run ごとに，`$TASKALIGN_RUNS_ROOT`，作業領域の `runs/`，`E:/runs`（USB の写し）の順に探す．

### 指標

三つの群を比べる指標は，`eval.json` の `official_gqa.accuracy` である．GQA 公式の評価器が，testdev に出した正解率（%）である．

- `intra_sim`・`inter_sim`・`separation`・`separation_d` は，整合が表現を動かしたかの確認に使い，仮説の証拠にはしない（§4.4）．`docs/` が引くのは `representation_stability` の値で，4,000 問を抜き取って一度に計算する．`test_metrics` の同じ名の値は，バッチごとに計算した平均である．
- 整合する場所が一つなら，これらの指標はそのままの名で並ぶ．複数なら，`eval.json` の `representation_stability` は `L16`，`L16@-2` のような場所の名で入れ子になる．学習中の指標には，全体の平均と，`separation_d/L16` のような場所ごとの値が並ぶ．
- 損失は `lm_loss` で比べる．`loss` は目的関数の値で，整合する群では補助項が乗る．
- 過学習の量は，学習データの一部を評価と同じ形で測った `train_eval` と，`val` の差で見る．

## 構成

```
taskalign/
  config.py          cfg．パスとデバイス
  types.py           モデルとプロセッサの型．モデルの実装との唯一の契約
  pairwise.py        コサイン類似度，ラベルの一致，部分空間の主角
  data/
    gqa.py             データセット，タスク署名，署名ごとに引くサンプラ
    _gqa_eval.py       GQA 公式の評価器．変更した箇所は囲いで示す
  models/
    smolvlm.py         SmolVLM．プロンプト，ラベル，表現の取り出し，部品の枝刈り
  training/          run を学習する
    run.py             Settings と run_training．1 run の組み立て
    trainer.py         三つの群と目的関数
    losses.py          整合損失
    logit_scale.py     学習する温度
    metrics.py         run が測る指標
  analysis/          済んだ run を読む
    experiment.py      報告する run と，その記録と重みの読み口
    statistics.py      平均，標準偏差，対にした差，信頼区間
    probing.py         線形プローブと，質問文だけを読む対照
    subspaces.py       部分空間の中と外で読む，幅の同じランダムな対照
    jacobian.py        答えの方向の引き戻しと，相対感度
    dependence.py      相対感度のマップ，掛ける位置の選択，§8.5 の表の行
    components.py      部品の重要度，残す部品，§8.6 の表の行
    perturbations.py   画像の加工と，画像を差し替える対照
    drift.py           加工による表現の動き
  utils/             JSON の読み書きと，run の名前
scripts/             走らせるもの（「走らせる」と「長いジョブを走らせる」）
```

コードは次の約束で組んである．

- `scripts/` には走らせるものだけを置く．二つ以上のスクリプトが使うものは，`taskalign/` に置く．
- `data/`・`models/`・`training/` は，どの実験の run かを知らず，要るものを引数で受け取る．`taskalign/` の中で `cfg` を読むのは `training/run.py`・`analysis/experiment.py`・`analysis/jacobian.py` だけである．別の研究に移すときは，`config.py`・`training/run.py`・`analysis/experiment.py` を差し替える．
- 要約統計は `analysis/statistics.py` だけが持つ．スクリプトごとに区間を作ると，同じ括弧が二つの意味を持ちうるからである．
- run が学習中と最終評価で測る指標は，`training/metrics.py` の `Evaluator` が持つ．trainer が足すのは，目的関数の内訳（`lm_loss`・`align_loss`・`temperature`）と，`track` の run が途中で求める部分空間だけである．
- 射影は学習しない．学習すると，表現を変えずに損失を下げられてしまうからである（§3.3）．

設計を変える口は，次のとおりである．

| 変えるもの | 口 |
| --- | --- |
| モデル | `types.py` の `VLM`・`VLMProcessor` を満たす実装を `models/` に足す．`representation` に `(B, L, H)` を返せば，データ，損失，指標，trainer はそのまま動く |
| 整合する層と位置 | `Settings.layers`・`Settings.positions`．位置はプロンプトの末尾から数え，`-1` が末尾．複数を渡すと，場所ごとの損失を平均する |
| 整合する方向 | `Trainer._project`．固定するなら `Settings.align_subspace` と `run_training(subspace=…)`，学習の途中で求め直すなら `Settings.track_subspace` と `run_training(tracker=…)` |
| 残す部品 | `SmolVLM.prune`．`Settings.keep` と `run_training(pruning=…)`．マスクは重みと一緒に保存され，読み戻すと同じ部品が削られる |

複数の層に同時に掛ける学習は，実装してあり，未実行である．分析は一つの層に掛けた run だけを読むので，その run を測るには `analysis/experiment.py` に手を入れる．

## docs の記述は，コードのどこか

式と手順の在処を，節の順に示す．数値を出すスクリプトは「分析」にある．決めた値の理由は，各ファイルの冒頭か，関数の docstring にある．

| docs | 実装 |
| --- | --- |
| タスク署名（§3.1） | `data/gqa.py` の `task_signature` |
| 整合損失（§3.2） | `training/losses.py` の `supervised_contrastive_loss` |
| 温度（§3.2） | `training/logit_scale.py` の `LogitScale`．温度の逆数を対数で持つ |
| 答えのトークンだけに掛かる損失（§3.2） | `models/smolvlm.py` の `SmolVLMProcessor._mask_labels` |
| 整合を掛ける位置（§3.3） | `models/smolvlm.py` の `SmolVLM._pool` |
| 署名を単位に引くバッチ（§4.1） | `data/gqa.py` の `MPerSignatureSampler` |
| 三つの群と，ラベルの並べ替え（§4.2） | `training/trainer.py` の `Trainer`・`Trainer._pair_labels` |
| 対にした差と信頼区間（§4.3） | `analysis/statistics.py` の `paired_difference`・`interval`・`t_critical` |
| 類似度と分離度（§4.4） | `training/metrics.py` の `representation_stability`・`cohens_d` |
| 正解率（§5.2） | `training/metrics.py` の `evaluate_gqa`．`data/_gqa_eval.py` を走らせる |
| 線形プローブ（§A.1） | `analysis/probing.py` の `fit_linear`・`signature_accuracy` |
| 言い回しプローブ（§A.1） | `analysis/probing.py` の `surface_matrices`．コードでは surface と呼ぶ |
| 形式の残差化（§A.1） | `analysis/probing.py` の `format_matrix`・`residualize` |
| 出力層が読む方向と，ランダムな対照（§A.4 第1段） | `analysis/subspaces.py` の `output_basis`・`random_bases` |
| 方向の引き戻し（§A.4 第2段） | `analysis/jacobian.py` の `pull_back`・`orthonormal` |
| 相対感度（§A.4 第3段） | `analysis/jacobian.py` の `sensitivities` |
| 画像の加工と，対照（§A.6） | `analysis/perturbations.py` の `wani_variants`・`image_swap`・`other_item_partners` |
| 加工による動きと，答えの変化（§A.6） | `analysis/drift.py` の `measure_run`・`summarize_run` |
| 相対感度のマップ（§8.5 第1歩） | `analysis/dependence.py` の `measure_map` |
| 掛ける位置の選び方（§8.5 第2歩） | `analysis/dependence.py` の `choose_positions` |
| 第2歩から第4歩までの表の行（§8.5） | `analysis/dependence.py` の `outcome` |
| 固定する部分空間（§8.5 第3歩） | `analysis/jacobian.py` の `answer_subspace` |
| 学習の途中で求め直す部分空間（§8.5 第4歩） | `analysis/jacobian.py` の `answer_tracker`．`Trainer._track` が呼ぶ |
| 部品の重要度と，残す部品（§8.6） | `analysis/components.py` の `component_importance`・`keep_masks` |
| 部品を削る操作（§8.6） | `models/smolvlm.py` の `SmolVLM.prune` |
| 整合を掛けるモデルに残す割合（§8.6） | `analysis/experiment.py` の `PRUNED_SHARE` |
| 表の行（§8.6） | `analysis/components.py` の `pruned_outcome` |
| 取り直した3群を読む指定（§8.7） | `analysis/experiment.py` の `RunSet`・`chosen_runs` |

§8.2 の測定と §8.3 の学習には，まだ実装が無い．
