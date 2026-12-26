# Nonlinear Structural Intervention Engine (NL-SIE)

**限られた記憶に何を残すと、あとで正しい介入を選べるでしょうか。**

ある処理が「A と B の両方」を必要とするとします。A だけが成立しているとき、B を変える必要があります。「A または B」と覚えていたら、すでに条件を満たしたと判断してしまいます。

NL-SIE は、論理条件の取り違えや記憶容量の違いが介入の選択にどう影響するかを、合成データで比較する研究用の Python パッケージです。[Structural Intervention Engine](https://github.com/boijaaa/Structural-Intervention-Engine) の初期版から分岐しました。

## すぐに試す

Python 3.10 以上と NumPy を使います。API キーは不要です。元の SIE と同じ Python パッケージ名 `sie` を使うため、別の仮想環境を推奨します。

```sh
python -m pip install "numpy>=1.24"
python -m sie.memory_benchmark --development 6 --test 3 --replication 3 --out runs/demo
```

これは小規模な動作確認です。下の表と同じ設定は [再現手順](V05_README.md) にあります。

## 同じ48バイトで何が変わったか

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

テストは `python -m unittest discover -s tests -v` で実行できます。

## License

[MIT](LICENSE)
