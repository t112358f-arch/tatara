# YaneuraOu SFNN net の tatara への逆変換

`net_from_yo` は YaneuraOu の SFNN 評価ファイル (nn.bin) を tatara の
LayerStack `.bin` へ逆変換する (`net_to_yo` の逆)。feature set と FT 出力 / 隠れ層の
次元は YaneuraOu の arch 文字列から自動検出するため、追加の指定は要らない。

```bash
cargo run --release -p net-from-yo -- \
  --input /path/to/yaneuraou/nn.bin \
  --output /path/to/tatara.bin \
  --assume-kingrank9   # progress kp abs の net は --assume-progresskpabs
```

## 合成 bucket (`--bucket-mode`)

`--assume-*` の代わりに `--bucket-mode <token>` を渡すと、hand / king / progress / router /
`wsb` を組み合わせた評価ファイルを読める。token は Network 名の末尾 token と一致しなければ
ならない。ファイルには token が示す block が全て必要で、読み取るのは次のとおり。

- `progress<N>`: 埋め込まれた進行度係数 (`progress.bin` と同じ並びに戻す)。bias が 0 以外の
  ファイルは tatara の進行度 model で表せないためエラー。
- `routerkpabs<N>`: router の重み (Q16.16)。dispatch 用 bias は推論側に無いので 0。
- `routerft<R>ft<R>`: 物理 FT (`ft_out + R` 列) から router の列を切り出し、評価 net の FT
  を `ft_out` 列に戻す。router の重みは FT と同じ 1/127 刻みの値になる。
- `wsb`: 共有 bucket も通常の LayerStack として 1 枠ぶん読む。

量子化 `.bin` は router 重みと進行度係数を持てないため、`--output` と同じ stem の sidecar
に書き出す (`--router-output` / `--router-ft-by-ft-output` / `--progress-output` で変更可)。

| 成分 | 書き出し先 |
|---|---|
| `progress<N>` | `<output>.progress.bin` |
| `routerkpabs<N>` | `<output>.router.ckpt` |
| `routerft<R>ft<R>` | `<output>.router-ftbyft.ckpt` |

この `.bin` を `nnue-train --init-from` に渡すと、同じ stem の router sidecar から router
も開始する。`net_to_yo --bucket-mode` も同じ sidecar を自動で使うので、変換の往復で router
が失われない。

```bash
cargo run --release -p net-from-yo -- \
  --input /path/to/eval/nn.bin \
  --output /path/to/net.bin \
  --bucket-mode progress8_routerkpabs16_wsb
```

## 対応する feature set と次元

`net_to_yo` と対称に、YaneuraOu SFNN の 5 feature set をいずれも tatara feature set
へ逆写像する (index は同一 Apery-BonaPiece 規約で恒等一致、並べ替え不要)。

| YaneuraOu feature | tatara feature set |
|---|---|
| `HalfKP(Friend)` | `HalfKp` |
| `HalfKA1(Friend)` | `HalfKaSplit` |
| `HalfKA2(Friend)` | `HalfKaMerged` |
| `HalfKA_hm1(Friend)` | `HalfKaHmSplit` |
| `HalfKA_hm2(Friend)` | `HalfKaHmMerged` |

FT 出力・隠れ層次元は arch 文字列から検出する。`Features=<name>(Friend)[<in>-><ft>x2]`
から feature と FT 出力を、`Network=` から L1/L2 出力を取る (既定 `SFNN-1536`(-V2) は
`HalfKA_hm2`/1536 専用で L1=16/L2=32、それ以外は生成器同形の
`SFNN_<key>_<ft>_<h1>_<h2>[_k3k3 | _progress<N>]` から `l1_out = h1 + 1`, `l2_out = h2`)。
LayerStack 数は末尾 token から決まり、`_k3k3` は 9、`_progress<N>` は N、token なしは 1。

## Threat と DenseConcat

arch 文字列の `Threat=` / `ThreatProfile=` / `ThreatWidth=` (部分幅) と `Head=DenseConcat` を読み取り、
FT 直後の Threat block (`i8`, `[threat index][幅]`) を `.bin` の Threat 重みへ復元する。
DenseConcat は top hash と各 LayerStack の hash が SplitSkip の値と `0x44434E43` の XOR であることを
要求し、Network 名の H1 を `fc_0` の出力数 (tatara の `--l1`) として読む。
`routerft<R>ft<R>` と Threat / DenseConcat の併用は変換できない。

## 変換できない入力

- version / top-level / feature-transformer / 各 LayerStack ハッシュのいずれかが
  YaneuraOu SFNNwoPSQT の固定値 (DenseConcat は XOR 後の値) と一致しない (SFNN 以外・破損ファイル)
- `ModelType=SFNNWithoutPsqt` でない (PSQT 付き) / 未知 feature
- `LayerStack=<n>` が Network 名の末尾 token の示す数と食い違う、`_k3k3_progress<N>` の
  ような複合 token、hand / 玉位置 9x9 等の他の token
- routing の主張と合わない (`--assume-kingrank9` に既定名 `SFNN-1536`(-V2) と `_k3k3` 以外、
  `--assume-progresskpabs` に 10 以上の LayerStack)
- Network 名の FT 次元が Features の FT 次元と食い違う、baseline 名なのに
  `HalfKA_hm2`/1536 でない等、arch 内の不整合
- FT 出力が 32 の倍数でない / 上限超過等、健全性ガード範囲外

YaneuraOu の派生実装には、9 stack の `_k3k3` 名の評価ファイルを読み、先頭 N 枠を進行度で
選んで使う build がある。このため Network 名だけでは routing を判別できず、
`--assume-kingrank9` か `--assume-progresskpabs` のどちらか一方の明示を必須にしている。
`--assume-progresskpabs` では `_progress<N>`・token なし・9 stack の `_k3k3` を受理し、
ファイルにある LayerStack 数のまま書き出す。進行度係数 (YaneuraOu では `nn.bin` と同じ
directory の `progress.bin`) と、9 stack の `_k3k3` 名で書かれた net の元の progress bucket 数は
ファイルに記録されない。tatara のツールは保存された bucket 数で進行度を等分するため、
後者の net は tatara では元の評価を再現できない (rshogi では bucket 数を別に指定できる)。
詳細は [tatara ↔ YaneuraOu 変換](net-to-yaneuraou.md) の「bucket routing」節。

## ファイル形式

YaneuraOu SFNNwoPSQT の 4 ハッシュ (version / top-level / feature-transformer /
network) は feature set・次元に依らず固定定数で、これらを検証する。FT は
signed LEB128 block (`COMPRESSED_LEB128` magic、実 YaneuraOu net では先頭に任意の
ASCII marker `_` が付く)、dense 層は bias の i32 LE、続いて 32 境界へ 0 padding した
canonical row-major i8 weight を読む。dense weight は YaneuraOu が実行用 SIMD layout へ
並べ替える前の順序で格納されているため、逆量子化してそのまま取り込む。

量子化 scale は FT が QA=127、dense weight が QB=64、dense bias が QA×QB=8128。
逆量子化は `net_to_yo` の量子化と対称で、量子化格子上の値は厳密に復元される
(tatara → `net_to_yo` → `net_from_yo` の往復は byte 完全一致)。
