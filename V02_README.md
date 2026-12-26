# Nonlinear Structural Intervention Engine (NL-SIE) v0.2.0

## 目的

過去のエントロピー臨界遷移モデルを観測・診断から介入選択へ拡張する、合成系の実験プロトタイプ。
既存SIE v0.1.0の実装は `nlsie/core.py`、旧CLIは `nlsie/cli.py` に保存した（旧READMEは LEGACY_README.md）。
従来のグラフ伝播を対照群として実際に実行する。人間の認知の再現を証明するものではない。

### 旧モデルの修正

旧100次元単位超球面モデルでは、D=||x-mean(x)|| <= 1、H<=ln(100) なので
E<=0.5+0.5 ln(100)=2.802585...。絶対閾値3.8は到達不能。
エネルギーが状態更新に入っていなかった点も分離する。
旧論文・旧コードは改変せず、こちらで明示的なフィードバックを持つ新しい実験系を設計した。
旧論文の振動子ネットワークや相転移の主張は本パッケージでは再検証していない。

## 実行 (Windows PowerShell / Python 3.10+)

ZIPを展開し、展開した nl-sie-v0.2.0 フォルダーをPowerShellで開く。

```powershell
python -m pip install numpy
python -m unittest discover -s tests -v
python -m nlsie.benchmark --cases 100 --out runs/reproduction
```

モデル誤差の条件（同じ100 seed、真の閾値/相互作用/エネルギー係数を隠れた値へ変更）：

```powershell
python -m nlsie.benchmark --cases 100 --mismatch 0.035 --out runs/reproduction-mismatch
```

APIキー、LLM、手動アノテーション、ネット接続は不要（NumPyの初回インストールを除く）。
既存CLIの動作確認: `python -m nlsie.cli examples/feedback.json --budget 3`。

## 数理構成

100変数：4個の介入可能 driver d、4個の自己帰還 gate g、92個の follower n。
各変数は [0,1]。単発のdriver変更 (累積L1 dose 0.10) を持続させる。
候補は単変数変更4個、半量ずつの同時2変数変更6個。係数はseedから生成し、一切学習しない。

    E(x) = 0.5 * 2 std(x) + 0.5 * H(x / sum(x)) / log(100)
    field_i = W_i d + sum_{j<k} Q_ijk d_j d_k + r_i g_i
              - theta_i + c_E (E(x)-E_ref)
    g_i(t+1) = (1-eta) g_i(t) + eta sigmoid(k field_i)
    n_j(t+1) = (1-eta) n_j(t) + eta (bias_j + weight_j g_source(j)(t))

ここで D=2 std(x) は立方体上の正規化されたコンセンサス制約からのRMS距離。
Eは[0,1]で、旧論文の単位超球面のEと直接比較できない。
c_E=.45, k=22, eta=.45 は設計値。正の自己帰還で複数の状態領域を作りうる。
明示的な非線形性はsigmoid、積項、状態依存Eに存在する。
閾値は臨界近傍を含むよう意図的に設計しており、自然に発見した閾値ではない。

## 評価

無介入の時間発展 x^0 と同一初期状態からの介入 x^a を比較する。
直接介入の4変数は波及評価から除外。

    D_t = mean_{i not in drivers} |x^a_i(t) - x^0_i(t)|
    impact = discounted_mean(D_t, t=1..24; lambda=.97)
    sensitivity = impact / (realized L1 dose + 1e-9)

選択はsensitivity最大（すべて同量）。臨界遷移の閾値はエネルギーに置かず、
独立した操作的指標を使用する：無介入gateが最後5ステップすべて0.3未満で、
介入gateがすべて0.7超なら持続的領域遷移1件。これは数学的な分岐点の証明ではない。
別途同じ固定driverでgate初期値を0.01/0.99として120ステップ後の分離を確認する。
相互作用は半量a,bで、F(a+b)-F(a)-F(b)+F(0) の非介入変数における平均絶対値。
この残差にはsigmoid等の非加算性も含まれ、積項だけを同定しない。
終点の活性gate集合のJaccard距離も補助出力する（選択スコアには未使用）。

## 7つの介入選択法

| policy | 選択方法 |
|---|---|
| random | 同じ候補集合の一様ランダム |
| sie_v0_1 | 旧Explorer、旧スコア、旧線形パルス伝播 |
| linearized | 新モデルの初期点ヤコビアンによる局所線形予測（境界クリップ付き） |
| nonlinear_1step | 非線形の1ステップ波及のみ |
| no_interaction | 積項を除去、初期driver入力に合わせて閾値補正 |
| no_energy | Eフィードバックを固定、初期点に合わせて閾値補正 |
| nonlinear_full | 完全モデルの24ステップ反実仮想波及 |

全選択を同じ実際のプラントで評価。完全一致条件ではfullは評価関数を直接最大化できる
オラクル的上限で、波及優位は原理的に期待される。真のプラントへのパラメータ誤差条件で
性能を追加検証する。アブレーションは **予測側** の除去であり、真の系のエネルギー因果効果の
検証ではない。パラメータ誤差は人工的な固定分布で、ノイズや未知のグラフ構造は未実装。

## 保存済み実験結果

`runs/pilot/` と `runs/mismatch/` に実行時の全候補・選択・診断結果を収録。
`RESULTS.md` に比較表と結論を記載。

- report.json: 集計、同一seed間のペア差、seed単位のbootstrap区間（2,000回、未補正）
- selections.csv: 各選択法の実際の結果
- candidates.csv: 全候補の真値と予測スコア
- diagnostics.csv: 遷移の存在、初期値依存性、相互作用

## 範囲と今後

v0.2.0 の非線形部は固定グラフ上の状態介入の合成検証器。
グラフの自動再構成、自然言語からの変数抽出、複数の逐次介入、未知の収束先の推論、
本人の認知機構の再現、旧モデルと同じ単位超球面上の動力学はまだ実装していない。
旧SIE v0.1.0の汎用JSON操作は旧CLIに残しているが、非線形部への直接移植は次版の課題。
次に、誤差幅・未知のグラフ・介入予算を変える別seed評価と、明示化された介入選択 vs
暗黙選択の独立した認知仮説検証へ進む。
