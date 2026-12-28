# Nonlinear Structural Intervention Engine (NL-SIE)

[English](README.en.md)

**限られた記憶に何を残すと、あとで正しい介入を選べるでしょうか。**

ある処理が「A と B の両方」を必要とするとします。A だけが成立しているとき、B を変える必要があります。「A または B」と覚えていたら、すでに条件を満たしたと判断してしまいます。

NL-SIE は、論理条件の取り違えや記憶容量の違いが介入の選択にどう影響するかを、合成データで比較する研究用の Python パッケージです。[Structural Intervention Engine](https://github.com/boijaaa/Structural-Intervention-Engine) の初期版から分岐しました。

## [介入の時刻と役割の反転](experiments/structural-intervention-dynamics/)

刺激を外せる期限、＋3σでの逆刺激、物語の登場人物が役割を替える条件を調べた実験データと再集計コードです。

## 追加実験　出力が同じ回路に、同じ手が効くか

480回路を全列挙すると、通常の出力は68種類、内部ゲートを一つ反転して出力を変えられるかどうかは109種類に分かれました。**同じ記録から両方に答えるには264種類の記号が必要です。** 1回路を入力が分かる前に固定長で記録し、全16入力で正答を保証すると、個別には7ビット、両方には9ビット必要です。

通常の入出力表だけを保存すると、外部入力を一つ反転する手は正しく選べます。操作対象を内部の2ゲートに限定すると、一手または「なし」を選ぶ正答率の上限は全7,680例で **72.97%** でした。

[2回路の例・計算方法](experiments/functional_compression/internal_interventions.md) · [検算コード](experiments/functional_compression/verify_circuit_choices.py) · [結果のJSON](experiments/functional_compression/results/circuit_choices.json)

Python 3.10以上の標準ライブラリで再現できます。

```sh
python experiments/functional_compression/verify_circuit_choices.py
```

## v0.6.0 — 関数計算のための圧縮と介入選択の十分性

既知のv0.5回路文法を全列挙し、目的ごとに必要な記号数を比較しました。元の回路の完全復元には480種類、最終出力の完全再現には68種類、正しい一手（または「なし」）の選択には65種類が必要です。最後の数は特定の単一モジュール・問い合わせ条件における最小値です。

48バイト制約の旧本試験90グラフに、新しい符号化方式を追加した結果です。

| 保持方式 | 平均保持量 | 規則再現率 | 介入成功率 |
|---|---:|---:|---:|
| v0.5 構造抽象化 | 39.7B | 73.6% | 73.6% |
| v0.6 回路番号 (index9) | 36B | 100% | 100% |
| v0.6 真理値表番号 (function7) | 28B | 45.9% | 100% |

計540グラフで再評価し、新方式は全グラフで介入成功率100%でした。v0.5の達成値は当時の符号化方式の性能であり、48バイトの限界ではありません。固定文法・デコーダ・対応表・作業領域は予算外です。介入の範囲は入力1ビット反転に限定し、未知の文法や人間の認知への一般化は未検証です。

[数学的な十分性条件・最小性の検証・再現手順](experiments/functional_compression/README.md) · [全2,700行の再評価データ](experiments/functional_compression/results/replay.csv)

```sh
python experiments/functional_compression/check.py
python experiments/functional_compression/minimum.py
python experiments/functional_compression/codec.py --out runs/functional_compression
```

## すぐに試す

Python 3.10 以上と NumPy を使います。API キーは不要です。Python パッケージ名は `nlsie` です。元の SIE（`sie`）と同じ環境に入れられます。

```sh
python -m pip install "numpy>=1.24"
python -m nlsie.memory_benchmark --development 6 --test 3 --replication 3 --out runs/demo
```

これは小規模な動作確認です。下の表と同じ設定は [再現手順](V05_README.md) にあります。

## v0.5の従来結果（同じ48バイト）

各回とも未見の90グラフで、出力を変える単一の入力操作を選びました。可能な操作がない場合の正しい判定も成功に含みます。

| 保持方法 | 第1評価 | 追加評価 |
|---|---:|---:|
| 3規則ずつまとめて保存 | 50.0% | 50.0% |
| 繰り返す構造を共有して保存 | 73.6% | 72.7% |
| 共有前に論理積を論理和に置換 | 33.7% | 33.2% |

構造の反復がない条件では、共有による改善はありませんでした。論理条件の置換は実験で意図的に加えた操作です。人間や LLM の内部で同じ変化が起きるかは調べていません。

[全結果](RESULTS.md) · [研究全体のまとめ](FINAL_RESEARCH_SUMMARY.md) · [集計データ](runs/structural_memory/report.json)

## 実験とコード

| 版 | 問い | 手順 |
|---|---|---|
| 0.1 | 局所的な変更はどこまで伝わるか | [グラフ伝播](LEGACY_README.md) |
| 0.2 | 非線形な波及を何ステップ予測するか | [非線形モデル](V02_README.md) |
| 0.3 | どの時点で介入するか | [履歴と時間](V03_README.md) |
| 0.4 | 事前の探索はコストに見合うか | [適応的な選択](V04_README.md) |
| 0.5 | どの論理構造を保持するか | [構造記憶](V05_README.md) |
| 0.6 | 介入だけに必要な情報はどこまで減らせるか | [関数計算のための圧縮](experiments/functional_compression/README.md) |
| 0.6 追加実験 | 出力の予測と内部への介入に同じ記録を使えるか | [内部ゲートの反転](experiments/functional_compression/internal_interventions.md) |

テストは `python -m unittest discover -s tests -v` で実行できます。

## License

[MIT](LICENSE)
