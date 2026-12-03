# DeepSeek V4.1 Flash 1017 を RTX PRO 6000 Blackwell 3枚で配信する

単一の x86_64 ホストで SGLang を起動し、3枚の SM120 GPU に tensor parallelism（TP=3）で重みを分割する。OpenAI 互換 API は `http://127.0.0.1:8910/v1`、モデル名は `deepseek-v4.1-flash-1017-uncensored`。チェックポイントは [dealignai のネイティブ FP8 / FP4 版](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8/tree/c19ca5ca4eaeb79d29fdf08aea8327da95b1116a) に固定している。

## メモリの割り当て

このホストは各 GPU が 97,887 MiB（95.6 GiB）、ホスト RAM が 122 GiB。Engram 約189 GiB はローカル NVMe 上の safetensors から必要な行だけを読む。元のチェックポイント約475 GiB を1セット置けばよく、起動時の pack は不要。

4枚の RTX での公開例と、TP=3 で attention head をパディングする MiaAI-Lab の実装を組み合わせる。後者の常駐重みの見積もりは約101 GiB/rank。DeepSeek の decoder は専用メソッド経由で正規化層を呼ぶため、CPU offload の対象を routed experts に限定する。既定は 16 GiB/rank（計48 GiB が目安）、入力と出力の合計で1,048,576トークン、同時実行1件、prefill は512トークンずつ。KV・一時領域のために CUDA graph と投機的デコードは無効にしている。[RTX の実行例](https://github.com/sybil-solutions/deepseek-v4.1-flash-4x-rtx-pro-6000) · [固定版の TP3 レシピ](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks/tree/64b02dea8681fb1d8e3a659ea432a8e9e9ba3995)

## 4K 設定での実機結果（2026-11-24）

全48 shard のヘッダーを検査し、全40層の重みロードは各 rank 約67秒。両 Engram 層は各 rank で NVMe バックエンドを使用した。本番の chat completions で「19 + 23」に `42`、「日本の首都」に「東京」と応答した。

| 同時1件、thinking 無効 | 実測 |
| --- | ---: |
| GPU 0 / 1 / 2 の使用量（短い生成後、ホスト上の他プロセスを含む） | 87,870 / 87,848 / 87,842 MiB |
| 同時点のホスト MemAvailable / swap 使用量 | 約31 GiB / 5.6 GiB |
| 入力19・出力64トークン、localhost で最初の本文を受信 | 0.76秒 |
| 同リクエストの開始からストリーム完了まで | 22.17秒（出力 2.89 tok/s） |

速度はウォーム状態で英語の数え上げを1回計測した値。長文と並列負荷は未計測。

## 1M 設定での実機結果（2026-12-01）

SGLang の起動ログでコンテキスト上限と KV プールがともに1,048,576トークンであることを確認した。prefill を2,048トークンずつにすると約72万トークン処理した時点で attention の一時バッファ確保に失敗したため、既定を512にした。

512トークンずつの prefill で実入力1,047,536トークンを処理し、最初の本文まで25分9秒。入力の中央に埋め込んだコード `72619384` に対し `72619384.` と返した。番号は一致し、末尾のピリオドのため完全一致判定は不合格だった。

同じ設定で速度ベンチを各条件2回実行した。約1K・4K・8K入力の最初の本文までは約1.8・4.9〜5.0・9.2秒。256トークン生成の実効速度は1件送信、2件同時送信ともに合計約2.93 tok/s。2件同時送信では、後に処理したリクエストの最初の本文まで約88秒だった。

## 起動

Docker Compose、NVIDIA CDI、Python 3.12 以降と Hugging Face CLI（`hf`）を使う。新規 checkout では以下を実行する。既に重みがある場合は `.env` の `MODEL_PATH` にそのディレクトリを指定する。

```bash
cp .env.example .env
docker run --rm --device nvidia.com/gpu=all ubuntu:latest nvidia-smi -L
python3 scripts/prepare-deepseek41-tp3.py --recipe-only
docker compose build llm
./scripts/fetch-model.sh
./scripts/preflight.sh
docker compose up -d llm
docker compose logs -f llm
```

初回の重みロードとカーネルコンパイル後に短い生成を自動で試す。ログの `Fresh inference passed` と `.cache/rtx6000/state/smoke.json` でその回の応答を確認できる。

```bash
curl -fsS http://127.0.0.1:8910/v1/models
curl -fsS http://127.0.0.1:8910/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1017-uncensored","messages":[{"role":"user","content":"19+23?"}],"max_tokens":32,"chat_template_kwargs":{"thinking":false}}'
docker compose stop llm
```

以前の DGX Spark 3台構成は [旧手順](README.deepseek41-spark.md) を参照。

## 再起動後に rootless Docker が GPU を見つけられない場合

ホストの `nvidia-ctk cdi list` には3枚が出るのに Docker が `unresolvable CDI devices` を返す場合は、`journalctl --user -u docker -b` と `systemctl status nvidia-cdi-refresh.service` の時刻を比較する。このホストでは Docker が `/var/run/cdi` をスキップした6秒後に NVIDIA が定義を生成していた。

`/run/cdi/nvidia.yaml` の生成後、`docker ps` で他のワークロードへの影響を確認してから `systemctl --user restart docker.service` を実行する。上記の GPU 確認コマンドで3枚が見えたら `docker compose up -d llm` で復旧できる。

このホストの `~/.config/systemd/user/docker.service.d/50-wait-nvidia-cdi.conf` には、Docker 起動前に定義ファイルを最大30秒待つ設定を追加した。時間内に定義ができなければ Docker 自体は起動する。
