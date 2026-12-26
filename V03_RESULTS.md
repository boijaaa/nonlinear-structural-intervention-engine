# v0.3 予備実験結果

100 seed × 3条件。各方式の介入用量0.10、1回、16ステップの評価窓と8ステップの解除後評価。

## 平均大域波及量

| タイミング | 一致 | 独立配置 | 逆配置 |
|---|---:|---:|---:|
| first | 0.05348 | 0.08114 | 0.10358 |
| random_time | 0.12057 | 0.11872 | 0.11269 |
| instant_low_activity | 0.22492 | 0.12961 | 0.06327 |
| current_forecast | 0.07232 | 0.11386 | 0.15467 |
| squeeze | 0.24327 | 0.14560 | 0.06208 |
| breakout | 0.08415 | 0.11372 | 0.13548 |
| structural_squeeze | 0.07067 | 0.07832 | 0.11173 |
| hindsight_time | 0.28943 | 0.30281 | 0.30849 |

## 状態遷移成功率（解除前）

| タイミング | 一致 | 独立配置 | 逆配置 |
|---|---:|---:|---:|
| first | 38% | 48% | 62% |
| random_time | 68% | 57% | 61% |
| instant_low_activity | 89% | 65% | 39% |
| current_forecast | 49% | 59% | 71% |
| squeeze | 95% | 67% | 36% |
| breakout | 50% | 55% | 65% |
| structural_squeeze | 45% | 49% | 63% |
| hindsight_time | 100% | 99% | 96% |

## Squeezeの解除後保持率

| 条件 | 解除前 | 解除後 |
|---|---:|---:|
| coupled | 95% | 95% |
| independent | 67% | 66% |
| opposed | 36% | 33% |

## 対応差（広がりのある解釈）

- coupled: squeeze - random_time = +0.12271 (95% bootstrap +0.09822～+0.14619)
- coupled: squeeze - instant_low_activity = +0.01836 (95% bootstrap -0.00478～+0.04131)
- independent: squeeze - random_time = +0.02688 (95% bootstrap -0.00355～+0.05603)
- independent: squeeze - instant_low_activity = +0.01599 (95% bootstrap -0.00860～+0.03961)
- opposed: squeeze - random_time = -0.05062 (95% bootstrap -0.07333～-0.02737)
- opposed: squeeze - instant_low_activity = -0.00119 (95% bootstrap -0.01999～+0.01863)

## 結論

- 一致条件ではSqueeze方式がランダムなタイミングを大きく上回る。逆配置では下回る。低変動自体が常に最善点ではない。
- 一致条件の瞬時低活動方式も高性能。ローリング履歴による追加改善は小さく、対応差の区間は0を含む。履歴が必要とまではいえない。
- 一致条件ではBreakoutまで待つと高感度窓から外れる場合が多い。この設計で3σ超過が最適な介入点であるとの仮説は支持されなかった。
- 出力側の構造変動監視は入力側と同義ではなく、今回の一致条件では成績が低かった。探索的追加方式である。
- 解除後保持は有限時間の状態保持であって、本物の認知的scarの実証ではない。
- 31件の単体テスト成功。基準期間後の監視器は8値に制限される。
