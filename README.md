# DeepSeek V4.1 Flash 1017 / SGLang on 4 DGX Sparks

4台のDGX Sparkを直結リングで構成し、SGLangで `deepseek-v4.1-flash-1017-uncensored` を配信する。APIはheadのポート `8910` の `/v1`。コンテキスト長262,144、KVプール524,288トークン、最大4リクエスト、DSparkブロックサイズ3を使用する。

## 配線

| rank | Compose profile | f0 の相手 | f1 の相手 |
| ---: | --- | --- | --- |
| 0 | head | worker1 f1 | worker3 f0 |
| 1 | worker1 | worker2 f1 | head f0 |
| 2 | worker2 | worker3 f1 | worker1 f0 |
| 3 | worker3 | head f1 | worker2 f0 |

光ポートはMTU 9000を使う。`.env` の `NCCL_IB_ADDR_RANGE` にRoCE用の /21 を指定し、先頭から8個の /24 に分割する。各rankのf0には、rank順に4・2・6・0番目（0起算）の /24 とその次の /24 を割り当てる。対向のf1も同じ2つのサブネットを使う。ホスト部はrank順に1・3・2・4。

## モデルとEngramの準備

全台で同じ4台用コードと `.env` を使う。稼働中のホストを切り替えるときは、先に旧ブランチの `.env` を退避する。新規セットアップでは `.env.example` を `.env` にコピーする。各ロールの `*_NODE_IP` に管理インターフェースのIPv4を記入し、vLLMを使う場合は `*_NODE_HOST` に各台の `hostname` と一致するSSH名を記入する。

- 元のチェックポイントは3台と共通。固定revision `c19ca5ca4eaeb79d29fdf08aea8327da95b1116a` の48 shardと設定・tokenizer等を含むディレクトリ一式（約475 GiB）を各台の `MODEL_PATH` に置く。管理LANからのコピーと `./scripts/fetch-model.sh` による取得の両方に対応する。
- Engramは各台で自分のrankの2ファイルを生成する（合計約47 GiB/台）。TP4は行の分割位置が変わるため、既存3台も新しい `ENGRAM_PATH` に生成する。旧TP3のpackは切り戻し用に保管する。
- SGLangの固定ベースイメージはFlashInfer MXFP4を使用する。TP=4、EP=2では各rankのexpert幅が1,152になり、128の倍数というカーネル要件を満たす。NCCLには同梱のswitchlessパッチを適用し、対角の2台への直接接続を要求するTree/PATを無効にする。

各台で表のロールを指定する。pack用PythonにはNumPyが必要。以下は新機体の例。

```bash
role=worker3
python3 scripts/prepare-deepseek41-tp4.py
python3 scripts/prepare-deepseek41-tp4.py --pack "$role"
docker compose --profile "$role" config --quiet
docker compose --profile "$role" build "$role"
```

## 配線後の確認と起動

4辺のIPとMTUを設定したら、各台で対応するロールの検査を実行する。`--network-only` は管理LANと両隣の4経路を確認し、MTU 9000のDF pingとIPv4 RoCEv2 GIDを検査する。通常の検査は重み、ローカルEngram、空きメモリも確認する。

```bash
./scripts/preflight.sh --role "$role" --network-only
./scripts/preflight.sh --role "$role"
```

全台の検査が通ったら、4ホストそれぞれで `docker compose --profile "$role" up -d "$role"` を実行する。rankは他のrankを待ち合わせるため、全台の起動を指示してからheadの準備完了を待つ。headでAPIと短い生成を確認する。

```bash
curl -fsS http://localhost:8910/v1/models
curl -fsS http://localhost:8910/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1017-uncensored","messages":[{"role":"user","content":"19+23? Reply with the number."}],"max_tokens":32,"chat_template_kwargs":{"thinking":false}}'
```

切り戻し時はTP4を4台とも停止し、元の3辺の配線・RoCEアドレス、3台ブランチ、退避した各台の `.env` を復元する。旧Engramと旧イメージを指定した3台のComposeで起動する。

## vLLM用プロファイル

vLLMを選ぶ場合は、同じrank配置と重みを使う。ローカルファイルの準備は `python3 scripts/prepare-spark-ds41f.py --stage-only`。配線と転送が済んだら各台でオプションを外して再実行し、モデルと実際のGIDを検査する。プロファイルは `.cache/spark-ds41f-1120/config/` に生成される。

| プロファイル | ページサイズ | 設定 |
| --- | --- | --- |
| `llm-tp4-4k-1m-x2.local.json` | 4 KiB | 1M×2、2.20 GiB KV/rank。この4台での実行検証は切り替え後 |
| `llm-tp4-1m.local.json` | 64 KiB + Memory Saver | 上流のTP4 ring sizing、1M、最大32シーケンス |

両方とも固定版 `spark-ds41f-1120` の `oneshot-ring4` を使用する。静的な `doctor` には、サイトで除外したGLP関連の2項目とAPI起動引数の差分が表示される。
