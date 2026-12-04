# Amazon Ergo on 3 × RTX PRO 6000 Blackwell

このブランチでは、1 台のホスト上で llama.cpp の OpenAI 互換 API を起動する。既定値は localhost:8910、モデル名 `ergo`、コンテキスト 131,072、同時リクエスト 1。GPU は CDI 経由で 3 枚を公開し、llama.cpp の layer split と自動 fit で VRAM とホスト RAM に重みを配分する。`--load-mode none` で CPU 側の重みも起動時に RAM へ読み込む。

## 初回セットアップ

Linux x86-64、Docker Compose v2、3 枚の GPU が使える NVIDIA CDI、Python 3.11 以上、curl、Hugging Face CLI の `hf` を使用する。準備にはローカル SSD の空き約 740 GiB が必要。取得元と組み立て後の GGUF を両方保持する。

```bash
./scripts/fetch-model.sh
docker compose up -d --build
docker compose logs -f llm
```

取得済みの hf CLI を使う場合は `HF_CLI=.cache/hf-cli/bin/hf ./scripts/fetch-model.sh`。取得と組み立ては初回のみ。再起動時は `docker compose up -d` でよい。`.env.example` に設定例がある。モデルを別ディレクトリに置く場合は `./scripts/fetch-model.sh /absolute/path` で準備し、同じパスを `.env` の `ERGO_MODEL_DIR` に指定する。

## 動作確認

```bash
curl -fsS http://127.0.0.1:8910/health
curl -fsS http://127.0.0.1:8910/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ergo","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":128,"temperature":0}'
```

## tailnet 内から使う

Compose の localhost:8910 に、systemd のユーザーソケットから転送する。この設定は既定の `HOST_PORT=8910` 用。リポジトリのルートで実行する。

```bash
systemctl --user link "$PWD/systemd/ergo-tailnet@.service" "$PWD/systemd/ergo-tailnet@.socket"
systemctl --user daemon-reload
systemctl --user enable --now "ergo-tailnet@$(tailscale ip -4).socket"
```

別ノードの OpenAI 互換クライアントには `http://<tailnet IPv4>:8910/v1` とモデル名 `ergo` を設定する。MagicDNS が有効なら IP の代わりにホストの MagicDNS 名も使える。アクセスできる範囲は tailnet のアクセスルールに従う。公開を止めるには `systemctl --user disable --now "ergo-tailnet@$(tailscale ip -4).socket"` を実行する。

## 131K コンテキストでの実測（2026-12-04）

コンテキストは入力と出力を合わせて 131,072 トークン。65K と同じ設定では最初のリクエストで GPU 0 の計算バッファ確保に失敗したため、`--fit-target 4096` と `--ubatch-size 128` を使用した。tailnet 経由、1 スロット、入力キャッシュなし、各条件 1 回のサーバー側計測値。

| 入力トークン | 入力処理 | 入力速度 | 256 トークン生成 | 生成速度 |
| ---: | ---: | ---: | ---: | ---: |
| 86 | 1.77 秒 | 48.7 tok/s | 15.77 秒 | 16.17 tok/s |
| 130,487 | 515.38 秒 | 253.2 tok/s | 14.78 秒 | 17.25 tok/s |

130,487 トークン入力後の出力には、中央に埋めた確認コードは現れなかった。

## 65K コンテキストでの実測（2026-12-04）

コンテキストは入力と出力を合わせて 65,536 トークン。tailnet 経由、1 スロット、入力キャッシュなしで各条件を 1 回測定した。時間と速度は llama.cpp のサーバー側計測値。

| 入力トークン | 入力処理 | 入力速度 | 256 トークン生成 | 生成速度 |
| ---: | ---: | ---: | ---: | ---: |
| 86 | 1.58 秒 | 54.6 tok/s | 13.89 秒 | 18.35 tok/s |
| 64,887 | 117.18 秒 | 553.7 tok/s | 14.71 秒 | 17.33 tok/s |

長い入力では、生成した 256 トークン中に入力中央の確認コードは現れなかった。

## 32K コンテキストでの実測（2026-12-04）

`ERGO_CTX=32768` で測定。tailnet 経由の chat completions で実入力 32,596 トークンを送り、中央に埋めた確認コード `587294` が返ることを確認した。キャッシュヒットは 0。サーバー計測の prefill は 58.3 秒（560 tok/s）だった。

## 8K 設定での実測（2026-12-03）

8,192 context、1 スロットで `/health` が `ok` を返した。OpenAI 互換の chat completions で次の応答を確認した。速度はそれぞれ 1 回のサーバー側 decode 計測値。

| 依頼 | 応答 | 出力トークン | 生成速度 |
| --- | --- | ---: | ---: |
| 19 + 23 を数字で回答 | `42` | 44（推論を含む） | 18.6 tok/s |
| 日本語で Python の二乗関数を依頼 | `def square(n):` と `return n ** 2` | 18（推論無効） | 18.7 tok/s |

生成後の GPU 0 / 1 / 2 の使用量は 95,580 / 95,654 / 95,712 MiB（各 97,887 MiB）。ホストの MemAvailable は約 44 GiB。長文・同時実行・コーディング品質のベンチマークは未実施。

## 重みの組み立て

antirez 版と ggml-org 版は同じ Ergo でも、トークナイザーの形式と残差ゲートの表現が異なる。`scripts/prepare-ergo.py` は次の 1,149 テンソルを単一の llama.cpp 用 GGUF にまとめる。出力は 364,070,114,688 バイト（約 339 GiB）。expert の量子化データはバイト単位でコピーする。

| 取得元 | 使用する内容 |
| --- | --- |
| antirez/ergo-gguf | 63 層 × 2 個の routed expert テンソル（up は IQ2_XXS、down は Q2_K）と最終 RMSNorm |
| ggml-org/Ergo-GGUF の第 7 シャード | 1,022 個の非 expert テンソル。llama.cpp 向けの残差ゲート、router、shared expert などを含む |
| 同第 1 シャードの先頭 16 MiB | SentencePiece トークナイザー、チャットテンプレート、モデル設定 |

この混合形式には単一の `general.file_type` を指定していない。b12939 の `/v1/models` は `(guessed) all F32` と表示するが、実際の expert は上表の量子化型でロードする。

元の GGUF をそのまま b12939 で開くと、必須キー `ergo.expert_weights_norm` の欠落でロードが停止する。Compose は CUDA 12.8 ランタイムに公式リリース b12939 のサーバーバイナリを組み込む。モデルの取得元、イメージ、バイナリは固定済み。ライセンスは取得先の `LICENSE.md` を参照。DeepSeek の RTX 3 枚構成は専用ブランチのコミット `12d553a` にある。

[antirez のモデルカード](https://huggingface.co/antirez/ergo-gguf) · [ggml-org の変換済みモデル](https://huggingface.co/ggml-org/Ergo-GGUF) · [llama.cpp の Ergo 対応](https://github.com/ggml-org/llama.cpp/pull/33485)
