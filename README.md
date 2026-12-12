# Ergo-UNCENSORED-JANGHT3.0 on 4 DGX Sparks

4台のDGX Sparkを直結リングで構成し、[`jjang-ai/ergo-dealignai-dgx-spark`](https://github.com/jjang-ai/ergo-dealignai-dgx-spark) のネイティブランタイム（`ergo_rank` / `ergofront`）をDocker Composeで動かして `ergo-uncensored-janght3` を配信する。APIはheadのポート `8910` でOpenAI Chat Completions (`/v1/chat/completions`)、OpenAI Responses (`/v1/responses`)、Anthropic Messages (`/v1/messages`) を提供する。既定構成はKVプール12,288ページ（786,432トークン / 768K共有プール、最大16,384ページ / 1Mまで設定可）、最大入力長 `MAX_MODEL_LEN=524288`（512K）、prefix cache有効、同梱DSpark投機デコード有効、最大同時実行3。KVプールは同時実行スロット間で共有されるため、`KV_PAGES` と `MAX_CONC` は合わせて調整する（全スロット稼働中にKVページが枯渇すると `E0156` で停止する）。

## 配線

既存の4台直結リング配線をそのまま使用する（再配線不要）。

| rank | Compose profile | f0 (`NEXT_DEV0/1`) の相手 | f1 (`PREV_DEV0/1`) の相手 |
| ---: | --- | --- | --- |
| 0 | head | worker1 f1 | worker3 f0 |
| 1 | worker1 | worker2 f1 | head f0 |
| 2 | worker2 | worker3 f1 | worker1 f0 |
| 3 | worker3 | head f1 | worker2 f0 |

光ポートはMTU 9000を使う。`.env` の `ROCE_ADDR_RANGE` にRoCE用の /21 を指定し、先頭から8個の /24 に分割する。各rankのf0には、rank順に4・2・6・0番目（0起算）の /24 とその次の /24 を割り当てる。対向のf1も同じ2つのサブネットを使う。ホスト部はrank順に1・3・2・4。コンテナ起動時に `scripts/ergo_config.py` が `.env` と `/sys/class/infiniband` のRoCEv2 GIDから `/state/fleet.conf` を動的生成する。

## モデルとパック済み重みの準備

全台で同じ4台用コードと `.env` を使う。稼働中の旧モデルから切り替えるときは、先に旧ブランチの `.env` を `.env.<old>.bak` へ退避する。新規セットアップでは `.env.example` を `.env` にコピーし、各ロールの `*_NODE_IP`（管理LAN `enP7s7` のIPv4）、`*_NODE_HOST`（各ノードの `hostname`）、`ROCE_ADDR_RANGE`（RoCE用 /21）を記入する。

- 元のチェックポイントは固定revision `617f998eb038db14a5f8efab34a039b665188a2d` の135 shard・`tokenizer.json`・同梱 `dspark/` 一式（約391 GiB）を各台の `MODEL_PATH` に置く。`./scripts/fetch-model.sh` による取得、または1台で取得したディレクトリを管理LAN（10GbE RJ45）経由で他3台へ同期する運用に対応する。
- パック済み重み（`rank<r>.e3w`、約97.8 GiB/台）は各台で自分のロール分を `PACKED_PATH` に生成する。生成時に `provenance-r<r>.json` が書かれ、起動時にチェックポイントと設定の一致を検証する。
- 上流ランタイムバイナリは `patches/ergo/source-lock.json` でrevisionとSHA-256を固定し、`python3 scripts/prepare-ergo-tp4.py` で `.cache/ergo-tp4/upstream` へ展開・検証する。`Dockerfile.ergo` はCUDA 13.0ランタイムベースイメージ（digest固定）にこれらと `libibverbs` を組み込む。

各台で自分のロール（`head` / `worker1` / `worker2` / `worker3`）を指定して準備する。

```bash
role=head
python3 scripts/prepare-ergo-tp4.py
python3 scripts/prepare-ergo-tp4.py --pack "$role"
docker compose --profile "$role" config --quiet
sudo docker compose --profile "$role" build "$role"
```

## 確認と起動

各台で対応するロールの検査を実行する。`--network-only` は設定・管理LAN・両隣の4経路（MTU 9000のDF ping）とIPv4 RoCEv2 GIDを確認する。通常の検査は135 shard、ローカルの `rank<r>.e3w`、空きメモリ（起動前に110 GiB以上）も確認する。

```bash
./scripts/preflight.sh --role "$role" --network-only
./scripts/preflight.sh --role "$role"
```

旧モデルのコンテナを全台で停止して空きメモリを確保した後、4ホストそれぞれで `sudo docker compose --profile "$role" up -d "$role"` を実行する。各rankはリング接続で他のrankを待ち合わせるため、全台の起動を指示してからheadの `/health` が応答するのを待つ。headでAPIと短い生成を確認する。

```bash
curl -fsS http://localhost:8910/health
curl -fsS http://localhost:8910/v1/models
curl -fsS http://localhost:8910/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ergo-uncensored-janght3","messages":[{"role":"user","content":"19+23? Reply with the number."}],"max_tokens":32,"enable_thinking":false}'
```

Anthropic Messages API (`/v1/messages`) と OpenAI Responses API (`/v1/responses`) も同じポート `8910` で利用できる。`head` コンテナ内では `ergofront` を `localhost:${ERGOFRONT_PORT:-8911}` で動かし、前段の `scripts/ergo_anthropic_proxy.py` が `/v1/messages` を `/v1/chat/completions` へ変換して、複数 `tool_result` の 1 対 1 `CodeExecutor` 展開、`<system-reminder>` の取り込み、一意な `tool_use.id` 発行、0 トークン／途中切断／欠落 `tool_call` 検知時のエラー返却、`thinking_delta` のまとめ送信（既定 512 文字または 5 秒ごと）、および `/v1/models` の `max_model_len` 表示と入力長上限を `MAX_MODEL_LEN`（既定 524,288 / 超過時は HTTP 400 で拒否）へ合わせる処理を行う。`ERGO_API_KEY` を設定した場合は `Authorization: Bearer <key>` または `x-api-key: <key>` を付与する。

## 外向き通信の制限（egress 隔離）

`ergo_rank` / `ergofront` はソース非公開のプリビルドバイナリのため、コンテナは専用非 root UID（`ERGO_UID=61234`）で実行する。各ホストで `scripts/egress-firewall.sh` を適用すると、この UID からの外向きパケットを次の 3 つだけに制限し、新規アウトバウンド接続や DNS 問い合わせをカーネル側（`nftables`）で遮断・カウントする。

1. ループバック（`lo`）
2. 4 本の直結光ポート（`ROCE_IF_NAME`）
3. 受信済み API リクエストへの返信パケットのみ（`ct state established,related`）

```bash
./scripts/egress-firewall.sh render        # 適用される nftables ルールを確認（sudo 不要）
sudo ./scripts/egress-firewall.sh apply    # .cache/.../state の所有者変更 + nftables 適用
sudo ./scripts/egress-firewall.sh status   # 適用ルールとドロップカウンタ確認
```

ホスト再起動後も維持する場合は、`./scripts/egress-firewall.sh render` の出力を `/etc/nftables.conf` へ含めるか、起動時に `apply` を実行する。解除は `sudo ./scripts/egress-firewall.sh remove`。

## 切り戻し

前モデル（DeepSeek V4.1 Flash TP=4）へ戻す場合は、4台とも `sudo docker compose --profile "$role" down` でErgoコンテナを停止し、旧ブランチへ切り替えて退避しておいた `.env` を復元し、旧ブランチのComposeで再起動する（配線とRoCEアドレスは共通のため変更不要）。
