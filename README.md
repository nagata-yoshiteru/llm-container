# DeepSeek V4.1 Flash 1214 DERISKED を DGX Spark 4台で動かす

[MiaAI-Lab v1.6](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/b338f887fa36a5d562d135f04c4b956a63e9d636) と [Blackfrost-Research の FP8 モデル](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8/tree/aa4197369d1c97db667bf5ae2f0cdd40b8489311) を使い、4台を直結したリングで OpenAI Chat Completions と Anthropic Messages を提供する。

標準構成ではテキスト・画像・動画を入力できる。動画は抽出したフレームを処理し、音声は扱わない。既定は8並列、各枠のコンテキストは 1,048,576 トークン、1リクエストの生成上限は 32,768 トークン。API は head のポート `8910` で待ち受ける。

## 1. 各台を準備する

- DGX Spark 4台に NVIDIA ドライバー、Docker Engine、Compose v2（GPU と追加ビルドコンテキスト対応）、NVIDIA Container Toolkit を用意する。
- カーネルは KHO 無効、io_uring 有効で使用する。KHO はカーネル既定で無効、または起動引数 `kho=off` が必要。起動前の空きメモリは各台 110 GiB 以上を確保する。
- 元のモデルを置く台には約 475 GiB、各台に変換済みの重みと Engram 用に約 120 GiB が必要。別途 Docker イメージ、ビルドキャッシュ、セッション保存用の空き容量を確保する。

以下は Ubuntu 24.04 と Bash での例。各台で同じコミットを使用し、以降のコマンドはリポジトリのルートで実行する。

```bash
sudo apt-get update
sudo apt-get install -y git patch python3 python3-venv python3-yaml nftables iproute2 iputils-ping rsync curl nano
mkdir -p ~/repos
cd ~/repos
git clone --single-branch --branch DGX-Spark-4-RING/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8 \
  https://github.com/nagata-yoshiteru/llm-container.git
cd llm-container
git rev-parse HEAD
nvidia-smi
sudo docker compose version
```

## 2. 配線とアドレスを設定する

管理 LAN は各台に異なる IPv4 を割り当てる。直結用の光ケーブルは各台の f0 を次の台の f1 に接続し、worker3 の f0 を head の f1 に戻す。1本のケーブルにつき2つのネットワークを使う。

下表は `NCCL_IB_ADDR_RANGE=10.40.0.0/21` の例。管理 LAN と重ならない範囲を選び、各インターフェースに **IPv4 を1つずつ、プレフィックス長 /24、MTU 9000** で設定する。列の順序は `.env.example` の `ROCE_IF_NAME` と `IB_HCA_NAME` に合わせる。

| role | rank | f0 の相手 | f0 root0 | f0 root1 | f1 root0 | f1 root1 |
| --- | ---: | --- | --- | --- | --- | --- |
| head | 0 | worker1 | 10.40.4.1 | 10.40.5.1 | 10.40.0.1 | 10.40.1.1 |
| worker1 | 1 | worker2 | 10.40.2.3 | 10.40.3.3 | 10.40.4.3 | 10.40.5.3 |
| worker2 | 2 | worker3 | 10.40.6.2 | 10.40.7.2 | 10.40.2.2 | 10.40.3.2 |
| worker3 | 3 | head | 10.40.0.4 | 10.40.1.4 | 10.40.6.4 | 10.40.7.4 |

## 3. 各台で設定とネットワークを確認する

`role` をその台の役割に合わせる。以降も同じシェルを使い、接続し直した場合は `role` と `rank` を再設定する。

```bash
role=head  # head / worker1 / worker2 / worker3
case "$role" in head) rank=0 ;; worker[123]) rank=${role#worker} ;; *) exit 1 ;; esac
ip -br -4 addr
ip -br link
ls /sys/class/infiniband
install -m 600 .env.example .env
nano .env
```

| 設定 | 入力内容 |
| --- | --- |
| `HEAD_NODE_IP`、`WORKER1_NODE_IP` ～ `WORKER3_NODE_IP` | 各台の管理 LAN の IPv4。4台で同じ対応表を使う |
| `NCCL_IB_ADDR_RANGE` | 直結用の /21。上表の場合は `10.40.0.0/21` |
| `ROCE_IF_NAME`、`IB_HCA_NAME` | 各台のネットワークデバイスと RDMA デバイスを表の順に指定 |
| `NCCL_IB_GID_INDEX` | 空欄で RoCEv2 の IPv4 GID を自動検出 |
| `DS_UID`、`DS_GID` | ホスト上の他の用途と重複しない専用 ID。既定は両方 `61234` |
| `DS_API_KEY` | head で設定する。空欄では認証なし。管理 LAN から利用する場合も設定を推奨 |
| `LISTEN_IFACES`、`EXTRA_LISTEN_IPS` | head で localhost と管理 LAN に追加する待受先。Tailscale を使う場合は `LISTEN_IFACES=tailscale0` |

全台で同じ `VISION` を使う。既定の `VISION=1` では、画像と動画の処理に使う元のモデルを変換後も head の `MODEL_PATH` に残す。テキスト専用で運用する場合は全台で `VISION=0` に設定する。

全台の配線とアドレス設定が済んだら、各台で次を実行する。準備スクリプトは v1.6 のソースと io_uring 用 seccomp プロファイルを取得し、SHA-256 を照合する。

エンジンには同梱の [Direct-MR 修正 PR #40](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/pull/40)（`8c754d6b`、#37 と #38 を含む）を適用する。パッチと適用後のソース全体も SHA-256 で検証する。`DSGB10_PF_W2_DMR` は未設定のまま、既定の有効状態で使う。

```bash
python3 scripts/prepare-deepseek41-tp4.py
python3 scripts/test-deepseek41-config.py
./scripts/preflight.sh --role "$role" --network-only
sudo docker compose --profile "$role" config --quiet
sudo docker compose --profile "$role" build "$role"
```

## 4. モデルを取得して配布する

head で固定リビジョンのモデルを取得する。`fetch-model.sh` が48個の重みファイルと設定を検査する。

```bash
python3 -m venv venv
venv/bin/python -m pip install huggingface_hub
./scripts/fetch-model.sh
```

10GbE 管理 LAN でコピーする場合は、head から各 worker に SSH 接続できるようにする。以下は全台の配置先が `~/repos/llm-container` で、`MODEL_PATH` が既定値の場合の例。各 worker で `./scripts/fetch-model.sh` を実行して個別に取得することもできる。

```bash
model_dir=$(sed -n 's/^MODEL_PATH=//p' .env)
for ip in $(sed -n 's/^WORKER[123]_NODE_IP=//p' .env); do
  rsync -a --partial --info=progress2 --exclude='.cache/' --mkpath \
    "$model_dir/" "$ip:repos/llm-container/$model_dir/" || break
done
```

元のモデルを置いた各台で、48個の重みが揃っていることと配布元のチェックサムを確認する。照合に失敗した場合は変換に進まない。

```bash
model_dir=$(sed -n 's/^MODEL_PATH=//p' .env)
(
  cd "$model_dir" || exit 1
  test "$(find . -maxdepth 1 -name 'model-*-of-00048.safetensors' | wc -l)" -eq 48 &&
    sha256sum -c --ignore-missing SHA256SUMS
)
```

## 5. 各 rank の重みを変換する

ほかの GPU ワークロードを停止し、`PACKED_PATH` には空のディレクトリを使う。各台で自分の rank だけを変換する。変換コンテナはネットワークを使わず、最後に GPU へ重みをロードして CRC を検証する。

```bash
packed_dir=$(sed -n 's/^PACKED_PATH=//p' .env)
mkdir -p "$packed_dir"
sudo docker compose --profile pack run --rm -e NODE_RANK="$rank" pack
```

元のモデルを置けない worker がある場合は、その rank の分を head で別のディレクトリに変換し、生成物だけを転送する。次は worker3 の例。worker3 側の変換は省略できる。

```bash
stage=./models/ds1214-stage-r3
mkdir -p "$stage"
sudo env PACKED_PATH="$stage" docker compose --profile pack run --rm -e NODE_RANK=3 pack
ip=$(sed -n 's/^WORKER3_NODE_IP=//p' .env)
dest=$(sed -n 's/^PACKED_PATH=//p' .env)
rsync -a --partial --info=progress2 --mkpath "$stage/" "$ip:repos/llm-container/$dest/" &&
  (cd "$stage" && sha256sum -- *.dsw *.bin *.json) | ssh "$ip" "cd repos/llm-container/$dest && sha256sum -c -"
```

## 6. 各台で外向き通信を制限し、起動前検査を行う

配信用の rank は専用の非 root UID で動作し、変換済みの重みを読み取り専用でマウントする。`apply` でファイル権限を整え、専用 UID の外向き通信を nftables で制限する。許可するのはループバック、直結用の4インターフェース、確立済みの接続への返信と関連通信。新規の外部接続や DNS 問い合わせは遮断する。

```bash
./scripts/egress-firewall.sh render
sudo ./scripts/egress-firewall.sh apply
sudo ./scripts/egress-firewall.sh status
./scripts/preflight.sh --role "$role"
```

`status` で対象 UID、インターフェース、末尾の `counter drop` を確認する。ホスト再起動時はルールを永続化するか、配信開始前に `apply` を再実行する。全台で preflight が `PASS` になってから起動する。

## 7. 起動する

**標準構成では、まず head で Vision エンコーダーを起動する。** `head` サービスを起動するだけではエンコーダーは起動しない。`VISION=0` の場合はこの手順を省略し、4台の起動に進む。

```bash
sudo docker compose --profile vision build vision
```

既存のテキスト配信から切り替える場合は、ビルド後に全台の `.env` に `VISION=1` を設定し、各台で `sudo docker compose --profile "$role" stop "$role"` を実行する。全 rank でセッション用のメモリ余裕が 2 GiB から 4 GiB に変わる。起動時に別の Compose ファイルでイメージを指定した場合は、停止と再作成にも同じ指定を使う。

head で次を実行し、エンコーダーが `127.0.0.1:18950` で接続を受け付けるまで待つ。

```bash
sudo docker compose --profile vision up -d --no-build --wait --wait-timeout 180 vision
```

**4台それぞれで** 次を実行する。各 rank は相互接続を待つため、head の起動完了を待たずに worker も起動する。

```bash
sudo docker compose --profile "$role" up -d --no-build "$role"
sudo docker compose --profile "$role" logs -f "$role"
```

head のログで `rank 0: ready` と `engine: connected` を確認する。`kept between requests` はリクエスト間で再利用できるセッションキャッシュの容量を示す。ログ表示は Ctrl+C で終了できる。

## 8. head で応答を確認する

以下は既定のポートとモデル名を使う例。認証を有効にした場合は入力欄に API キーを入力する。無効の場合は空のまま Enter を押す。

```bash
curl -fsS http://127.0.0.1:8910/health
read -rsp 'API key: ' key
echo
printf 'Authorization: Bearer %s\n' "$key" | curl -fsS -H @- http://127.0.0.1:8910/v1/models
printf 'Authorization: Bearer %s\n' "$key" | curl -fsS -H @- http://127.0.0.1:8910/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214-DERISKED-FP8","messages":[{"role":"user","content":"19+23? Reply with the number."}],"max_tokens":32,"chat_template_kwargs":{"thinking":false}}'
unset key
```

`/health` が `ok` を返し、モデル一覧に指定のモデルが表示され、チャットで `42` が返ればテキスト配信の確認は完了。

`VISION=1` の場合は head で画像の応答も確認する。次のコマンドは赤一色の PNG を生成し、`.env` のポート、モデル名、API キーを使ってローカルの `/v1/chat/completions` に送る。初回は画像用の重みを読み込むため時間がかかる。

```bash
python3 scripts/check-deepseek41-vision.py
```

`HTTP 200` と `red` が成功の目安。`400 image, audio and video input are not supported` なら、head が再作成されて `dsfront` に `--vision-addr 127.0.0.1:18950` が渡ったか確認する。エンコーダーへの接続に失敗した場合は `sudo docker compose --profile vision logs --tail 60 vision` で起動ログを確認する。
