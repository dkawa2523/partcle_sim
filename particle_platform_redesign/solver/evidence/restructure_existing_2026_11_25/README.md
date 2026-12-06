# 既存計算を空間・時間拡張の責務構成へ移す実行記録

対象は現行XY/RZ meridional、静的/固定topology線形時間場、全既存model、入力作成から結果再利用までです。
[設計記録](../../../reviews/foundation_spacetime_design_2026-11-25.md)のC0/C1を実装し、3D輸送・native3D・分布sampling・mesh生成は後続工程として保持します。
基点HEADは `d8d8bbf9c02939d6e283fe016244bf4b2c16e342`、開始時点の未コミット設計文書も引き継ぎました。
現在の所有表は[architecture](../../../architecture_proposal.md)、通常利用は[solver README](../../README.md)です。

## 実装した処理と整理

共通prepareはpreparation、同stageのfield/座標/physicsと区間proofはdynamicsへ実bodyを移しました。
engineは親時計・release・accepted checkpoint・single writer、transportは共通slab・accepted prefix・応答・残時間を維持します。
fieldのruntime/binding、空間/時間/区間評価と固有kernel、geometryのdomain/runtime/connectivity/index/planarを分離しました。
旧fields.py、field_numerics.py、geometry.pyと旧入口は撤去し、空の互換re-exportはありません。
MotionMapは既存XY/RZだけを解決し、geometry/query/motion/axisの役割を明示します。
要素tagと局所node数を分離し、active-indexの構造検査はcpuへ統合、lifecycle/cursorの再開検査はengineへ残しました。

通常CSV入口はmapping5へ統一し、field別snapshot列で静的・時間系列を読みます。
同じbytesによるparse/hash、全snapshotのID・座標・単位/基底・有限性と時計を照合し、同じpublisher/check/runへ渡します。
xy-time-fieldも編集可能なCSV/mapping/recipeを持ち、release workflowへ自前CSV系列の解析例を接続しました。
既存のcatalog、source realized row、単一engine、ResultView/cohort、case不要の結果consumerは維持しています。

文書検査は既存checkerへdocuments/report/allのscopeを設けました。default allとreportはcurrent hash不一致を引き続き拒否します。
新しい常設診断や一般plugin/DI/契約frameworkは追加していません。

## 独立レビューと修正

利用者reviewで、系列入力エラーへfield/path/timeを一度付加するよう修正しました。
開発者reviewは旧bodyの移動・owner/依存・caller・proof/commit・active-indexを照合しました。
科学reviewで、移動前からあった巨大な有限snapshot時刻間隔のoverflowを特定しました。
線形補間の比をその場合だけ1/2 scaleで安定評価するFIELD_TIME_REVISION v3へ変更し、端点・中点等と範囲外の回帰を追加しました。
この修正は数値規則の変更であり、module移動と区別します。通常の有限幅の演算順は変更していません。

## 実行した確認

詳細は[verification.json](verification.json)の199-file実行source map、環境、command、各receiptへ束縛しています。
productionは70 Python filesです。変更していない物理・積分・RNG等の元bytesを保持し、実変更fileも元の改行規約を維持しました。
最終byte整理前後のv3 wheelは全70 Python filesのASTが一致し、最終wheel/source/installedのPython bytesも一致しています。

| 確認 | 実測結果 | 証拠・限界 |
|---|---|---|
| verification + public scenarios | **1,355 passed / 1 skipped、753.47 s** | 新しいNumba cacheでv3も確認。skipはWindowsが開いた元handleの置換を拒否する試験。故障入力budgetのoverflow warning 1件は既存の拒否確認 |
| 外部COMSOL/gas-collision tools | **168 passed、51.85 s** | 追跡済み小型native XY参照とsynthetic/独立式を使用。model_dataset・COMSOL license・新規native solveは不要。native parityではない |
| 修正後のCLI・docs/snapshot・result integrity | **42 passed / 1 skipped、20.18 s** | query/motion/axis表示、文書scope、hash、host拒否のskip理由を確認 |
| lock / Ruff / Pyrefly / import / complexity | 成功、型error 0、役割契約6件、全関数CC < 16 | 検証scopeを科学精度の一括認定へ広げない |
| [installed wheel](installed_wheel.json) | API四操作、console/module、2 workers、finite/point contact、時間場が成功 | source/wheel/installed全70 Python bytes・metadata・READMEが一致 |
| [checkout不要workflow](installed_workflow.json) | 13 commands、5例題、自前static/time CSV、cache/surface、元caseなしconsumerが成功 | runtime依存だけの別環境・空cwd。source checkout/fixture importなし |
| [before/after公開payload](public_payload_comparison.json) | 5例題の全科学payloadとowned memory planが同一 | final/release/boundary/failure/lifecycle、全frame/probe。精度の根拠は別の独立oracle |
| [P14 smoke](p14_smoke.json) | smoke preset全8観測、1 repeat、最大owned plan 60,394,325 B | regular/P1/Q1、field/event/outputの選択行。全scale matrix・速度改善を認定しない |
| [Brownian smoke](brownian_smoke.json) | 32粒子、4観測が完了 | 小型の確率path/資源characterization。用途ensemble精度の認定ではない |
| [process sample](process_sample.json) | 256粒子・320 macros・1/2 workers、科学payload同一、failure 0、残存child 0 | public end-to-endは1.539 s / 7.423 s。各1回のlocal値で、小型では起動費用を含む。scalingや因果的速度差を認定しない |

全体suiteの1 skipは、理由を付けて再実行した`test_result_integrity.py:173`のhost制約と一致します。
Numbaはleaf変更前の親compiled cacheを再利用する場合があるため、v3確認と最終suiteは新cacheで実行しました。
実行sourceは初期v3と最終reviewed wheelのAST同一性、最終raw bytesのbindingを区別して記録しています。
sourceと科学条件を保持した検査であり、全OS・全model直積・3D・実験妥当性を認定しません。

## 主要経路と未実行の区別

機能選択、init/create、geometry/field CSV、realized internal/surface、cache、縮約電場、check/run/resume、
state/event、worker、durable result、同一cohortのanalysis/export/viewを、公開scenarioとinstalled workflowへ対応付けました。
外部V&V・reportはcoreの依存にせず、nativeとの比較意味とsource-boundな保存評価を保持しました。
各ownerの限定確認だけで全体を成功扱いせず、上表の全体suite・公開一巡・独立式と最終byte照合で統合を確認しました。

3D輸送、native3D input、分布sampling、回転/volume meshing、時間窓storageは未実装です。
これらは[実装計画C2以降](../../../implementation_plan.md)と詳細設計の対象で、今回の既存計算移行の成功を代用しません。
Linux solver suite、remote CI/push、COMSOL再計算、大規模performance matrixは今回未実行です。
保存COMSOLの表示には[historical assessment](historical_assessment_projection.json)を使い、元のrowsと実行identityを保ちます。

## 追加・削減で変わる受渡し

| 変更例 | 現在の変更単位 | 維持する経路 |
|---|---|---|
| 同区分の別熱泳動model | physics catalog/plan、固有式・適用域・global/local bound、compiled binding、dynamicsのstage/proof compositionと独立oracle | 既存state/path/methodで表せる場合、publisher・時計・worker・writerは変更不要 |
| 新しい力の区分 | required field/metadata、同stageの力、全bounds/constant証明、説明・容量。新stateが本当に必要かを区別 | 新しい力だけなら不要な永続列や別engineを作らない |
| 新しいstate | source初期値→stage/dense→hit/remainder→cpu/resident→checkpoint/result/clientを縦切り | accepted commitと同stage連成、単一engineを維持 |
| time-field例題だけを減らす | EXAMPLESの登録と専用生成、README/report。新しい`release_workflow._temporal_csv_case`の明示例題依存も置換する | 時間場能力を残すなら自前CSVの解析一巡・temporal kernel/clock/boundsを維持 |

これは変更波及の確認で、不要なmodel追加や教材削除を今回行ったという意味ではありません。

## 再実行する

独立solver directoryで、新しい出力先を使います。checkoutの標準gateは[quality tooling](../../../quality_tooling_plan.md)、
installed一巡は`tests/release_workflow.py`、wheelのbyte・process確認は`tests/release_smoke.py`です。

```console
uv run --locked python -m pytest tests/verification tests/scenarios -q
uv run --locked python -m pytest tools/vv/comsol/tests tools/vv/gas_collision/tests -q
uv run --locked python scripts/check_documentation.py --scope documents
uv run --locked python -m tests.performance.p14_matrix --suite smoke --repeats 1 --warmups 1 --memory-limit-mb 1024 --json NEW_P14_REPORT
uv run --locked python -m tests.performance.b03_characterization --particles 32 --repeats 1 --warmups 1 --json NEW_BROWNIAN_REPORT
uv run --locked python -m tests.performance.process_workers --output NEW_DIRECTORY --particles 256 --macro-steps 320 --workers 1 2 --repeats 1 --memory-limit-mb 1024 --output-mode sample
```

reportのsource/query/build/表示確認は[別記録](report_verification.json)とし、科学実行recordへ循環hashを作りません。

