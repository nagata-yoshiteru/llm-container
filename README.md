# DeepSeek V4.1 Flash 1214 DERISKED / DGX Spark 4台リング

[MiaAI-Lab v1.2](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/69c70358cf9db869623f98299aca9d4e7c4223a4) の `dsgb10_rank` と `dsfront` で [Blackfrost-Research の 1214 DERISKED FP8](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8/tree/aa4197369d1c97db667bf5ae2f0cdd40b8489311) を配信する。上流の `start-switchless.sh` と同じ引数生成を利用し、各台のプロセスは Compose で管理する。コンテナに SSH 鍵は不要。

- 管理 LAN の head と localhost のポート `8910` で OpenAI Chat Completions、Anthropic Messages、`/v1/models`、`/health`、`/metrics` を提供する（`dsfront` は仕様上ワイルドカードアドレスへのバインドを拒否するため、Tailscale 等ほかのインターフェース経由でも API を受ける場合は `.env` に `LISTEN_IFACES=tailscale0` または `EXTRA_LISTEN_IPS` を指定する）。Ergo の `/v1/responses` や独自プロキシの機能は含まない。`DS_API_KEY` を空にすると認証なし。設定時は Bearer または `x-api-key` を使う。
- このリポジトリの既定値は `SLOTS=8`、`BIG_SLOTS=8` で、全8枠がそれぞれ 1,048,576 トークンに対応する。各 rank の DSW は 77,719,715,840 バイト（72.38 GiB）。実行用 KV は約7 GiB/台で、上流の16枠設定より約7 GiB/台少ない。セッションキャッシュの容量は起動時に4台の空きメモリから自動で決まる。
- [Mia-AiLab EXL3 2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) はこの Blackfrost 版を量子化したもの。41 shard の `.trellis`、`.mul1` 等は上流の `engine/weights/plan.cpp` の分割規則に合わない。変換には行列の復元、分割された `wo_a` の結合、FP8/MXFP4 への再量子化、外部 Engram の補完と精度検証が必要。EXL3 を直接使うにはローダーと演算カーネルの移植も必要になる。この構成は量子化元の48 shardを使う。

## 配線

| rank | Compose profile | f0 の相手 | f1 の相手 |
| ---: | --- | --- | --- |
| 0 | head | worker1 f1 | worker3 f0 |
| 1 | worker1 | worker2 f1 | head f0 |
| 2 | worker2 | worker3 f1 | worker1 f0 |
| 3 | worker3 | head f1 | worker2 f0 |

光ポートはMTU 9000を使う。`.env` の `NCCL_IB_ADDR_RANGE` にRoCE用の /21 を指定し、先頭から8個の /24 に分割する。各rankのf0には、rank順に4・2・6・0番目（0起算）の /24 とその次の /24 を割り当てる。対向のf1も同じ2つのサブネットを使う。ホスト部はrank順に1・3・2・4。

## ファイルの準備

各台で同じブランチを使う。旧モデルの `.env` は切り替え前に各台で退避し、`.env.example` を基に4台共通の `.env` を作る。`*_NODE_IP` は管理 LAN の IPv4、`NCCL_IB_ADDR_RANGE` は直結用の /21。Ergo の `ROCE_ADDR_RANGE` と `ROCE_GID_INDEX` はここでは `NCCL_IB_ADDR_RANGE` と `NCCL_IB_GID_INDEX` に対応する。後者は空欄で自動検出。各台で KHO を無効にする。上流が使う `kho=off` の明示指定に加え、起動引数に指定がなく実行中のカーネル構成で既定無効と確認できる場合も許容する。Docker には NVIDIA Container Toolkit と Compose v2 が必要。

```bash
# 各台で実行。ソースと io_uring 用 seccomp 設定を SHA-256 で照合
python3 scripts/prepare-deepseek41-tp4.py
python3 scripts/test-deepseek41-config.py  # PyYAML が必要
# モデルを取得する台で実行。旧 .env のまま先行取得するときは --example を追加
./scripts/fetch-model.sh
```

`MODEL_PATH` に約475 GiB。取得したファイルは10GbE管理 LAN で他の台へコピーできる。配布時は Hugging Face の `.cache/` を除き、各台で `(cd "$MODEL_PATH" && sha256sum -c --ignore-missing SHA256SUMS)` と48 shardの存在を確認する。変換済みファイルだけを置く台では元のチェックポイントは不要。

## ビルドと変換

各ホストの役割を表に合わせる。変換は GPU を使用し、最後の CRC 検証で約72 GiBの重みをロードする。稼働中モデルと同時に実行せず、旧コンテナを停止してから行う。`PACKED_PATH` は今回専用の空ディレクトリから始め、各台に DSW と Engram 約120 GiB、別途イメージ、セッション用の空き容量を確保する。

```bash
role=head                         # head / worker1 / worker2 / worker3
case "$role" in head) rank=0 ;; worker[123]) rank=${role#worker} ;; *) exit 1 ;; esac
./scripts/preflight.sh --role "$role" --network-only
sudo docker compose --profile "$role" config --quiet
sudo docker compose --profile "$role" build "$role"
mkdir -p "$(sed -n 's/^PACKED_PATH=//p' .env)"
sudo docker compose --profile pack run --rm -e NODE_RANK="$rank" pack
```

元の重みを保存できない台の分は、余裕のある台で別の出力先を指定して作成できる。例えば rank 3 の場合は以下を実行し、出力ディレクトリの内容だけを worker3 の `PACKED_PATH` に同期する。worker3 もビルドと preflight は必要。

```bash
mkdir -p ./models/ds1214-stage-r3
sudo env PACKED_PATH=./models/ds1214-stage-r3 docker compose --profile pack run --rm -e NODE_RANK=3 pack
```

変換では上流の `dsw_convert`、`dsw_verify`、`engram_pack`、`dsw_load --verify-crc` を使用。起動時は DSW の rank・形式・長さ、Engram 2本の範囲、tokenizer、ハッシュマップ、変換記録を照合する。ヘッダー検査だけで全データの完全性は保証できないので、コピー時のチェックサムも照合する。

## 起動と確認

全台の `./scripts/preflight.sh --role "$role"` が成功したら、4台それぞれで以下を実行する。各 rank は相互接続を待つため、head の準備完了を待たず全台の起動を指示する。Compose プロジェクト名は `llm-ds1214`。

```bash
sudo docker compose --profile "$role" up -d --no-build "$role"
sudo docker compose --profile "$role" logs -f "$role"
```

画像・動画を使う場合は `.env` の `VISION=1` を設定し、head で配信開始前に `sudo docker compose --profile vision build vision` と `sudo docker compose --profile vision up -d --no-build vision` を実行する。上流のエンコーダーが head の元の重みを読み、`127.0.0.1:18950` で待ち受ける。初期設定はテキストのみ。

head で認証なしの場合の動作確認例。

```bash
curl -fsS http://127.0.0.1:8910/health
curl -fsS http://127.0.0.1:8910/v1/models
curl -fsS http://127.0.0.1:8910/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214-DERISKED-FP8","messages":[{"role":"user","content":"19+23? Reply with the number."}],"max_tokens":32,"chat_template_kwargs":{"thinking":false}}'
```

停止は各台で `sudo docker compose --profile "$role" stop "$role"`。画像・動画を有効にした場合は head で `sudo docker compose --profile vision stop vision` も実行する。Ergo へ戻すときは全台停止後に元のブランチと各台の退避済み `.env` を復元する。旧モデルの重みと状態は別ディレクトリに残る。

## 外向き通信の制限（egress 隔離）

各 rank コンテナは専用非 root UID（既定 `DS_UID=61234`, `DS_GID=61234`）で起動する。各ホストで `scripts/egress-firewall.sh` を適用すると、この UID からの外向きパケットを次の 3 つだけに制限し、新規アウトバウンド接続や DNS 問い合わせをカーネル側（`nftables`）で遮断・カウントする。

1. ループバック（`lo`：ヘルスチェック・任意構成の head ローカル vision エンコーダー）
2. 4 本の直結光ポート（`ROCE_IF_NAME`：RoCEv2 RDMA とリング初期化 TCP）
3. 受信済み API リクエストへの返信パケットのみ（`ct state established,related`）

```bash
./scripts/egress-firewall.sh render        # 適用される nftables ルールを確認（sudo 不要）
sudo ./scripts/egress-firewall.sh apply    # 権限整備（runtime / packed / scripts）+ nftables 適用
sudo ./scripts/egress-firewall.sh status   # 適用ルールとドロップカウンタ確認
```

ホスト再起動後も維持する場合は `./scripts/egress-firewall.sh render` の出力を `/etc/nftables.conf` へ含めるか、起動時に `apply` を実行する。解除は `sudo ./scripts/egress-firewall.sh remove`。
