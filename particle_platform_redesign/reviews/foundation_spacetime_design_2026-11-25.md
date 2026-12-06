# 3D・時間変化を含む粒子輸送基盤の設計記録

調査・設計日: 2026-11-25。基点: `d8d8bbf9c02939d6e283fe016244bf4b2c16e342`、
branch: `docs/platform-consolidation`。調査対象には開始時点の未コミット設計文書を含みます。
本書は設計作業時点の利用経路・責務・構成と、その根拠を残す実装引渡し記録です。**3D機能の実装、数値資格、実行結果を示す文書ではありません。**
本書の「今回」は設計作業を指し、その作業ではproduction等を変更していません。その後のC0/C1実装と確認は
[再構成実行記録](../solver/evidence/restructure_existing_2026_11_25/README.md)、現在の所有はarchitecture、残る工程は実装計画を参照してください。

現行のmodule所有表は[architecture](../architecture_proposal.md)、現在の提供能力は[製品仕様](../product_specification.md)が所有します。
本書はそれらに未実装構成を混在させず、将来の責務と変更理由を記録します。式と幾何は[RZ-XYZ数値設計](../solver/docs/rz_xyz_design.md)、
分布・回転meshは[入力準備設計](../solver/docs/rz_xyz_preparation.md)、時空間評価は[場設計](../solver/docs/spacetime_field_design.md)、
工程ごとの対象物理と受入条件は[実装計画](../implementation_plan.md)へ分担します。
新しい設定key・schema番号・空moduleをこの記録だけで有効にしません。設計時の旧source名・static限定等の観察は移行前の根拠であり、現在の能力一覧ではありません。

## 1. 利用目的と基盤の担当範囲

利用者は、外部で得た静止形状と背景場、粒子の初期条件・放出条件から、軌道、到達先・時間、残存と停止、
空間分布の時間変化を調べます。背景場は静的、または離散時刻で与えられます。対象には既存XY/RZ meridional、
RZ場を参照するXYZ運動、直接3D geometry/fieldを使うXYZ運動を含めます。
静的RZ＋XYZを最初に完成させる順序と、全体をそこへ限定することは区別します。

| 利用者と判断 | 入力・選択 | 必要な完成物と利用 |
|---|---|---|
| 装置・輸送を調べる利用者 | 自分のgeometry/field、realized粒子、force/charge/wall、数値条件 | 条件・失敗範囲を説明できる軌道と到達量。caseなしで再集計・export・表示できる |
| 2D解析結果を活用する利用者 | RZ場、断面mesh、分布または相関row、方位・速度・weightの仮定 | 場の回転参照とXYZ計算、分布からの新source、保存pathの回転表示を区別して使う |
| 完全3D入力を持つ利用者 | native XYZ node/cell/face、場、時刻列、source | RZ変換を経由せず同じcheck/run/resultへ入る。surfaceだけ、点群だけの場合の不足が分かる |
| 時間変化を調べる利用者 | 背景場snapshot、source rate、要求観測時刻 | stage時刻の場で解いた軌道と、同じ母集団の時間別集計。保存間隔と粒子dtを独立に判断する |
| 次の開発者・科学評価者 | 明示model、入力意味、stage/bounds、独立reference | 追加・削減するownerと影響が追え、実用的対応・数値資格・実験妥当性を別に評価できる |

基盤は入力正規化・source生成client、単一粒子輸送core、結果consumer、外部V&Vを担当します。
背景の流体・伝熱・詳細plasma全体の再計算、任意CAD修復、動くmesh/壁、粒子間衝突・二方向連成を暗黙に引き受けません。
縮約電場builderの現行gas-only RZ/P1範囲を、粒子XYZ化だけを理由に完全3D場solverへ拡大しません。

### 「分布」の三つの意味と時間

背景のE/u/T/密度はforce/rateの入力です。sourceの発生率・fluxは新しい粒子をrealizeする入力です。
粒子のoccupancy・濃度は状態の集計、または新sourceを作る条件です。同じ「分布」でも一つの補間器へ押し込みません。
濃度snapshotの差を出生率と解釈して粒子を注入したり、濃度補間だけで速度・ID・軌道を復元したりしません。
保存frameから新sourceを作る場合は新しいrelease epochと仮定を持ち、checkpoint復旧とは区別します。

背景場は初回、固定topology上の区分線形時間補間とします。各field固有の時計を持ち、stage位置・時刻で評価します。
移動mesh、周期延長、不連続切替、高次時間補間、連続時間の元データ精度は別の条件を閉じる拡張です。
初回の全snapshot常駐と、必要になった時のwindow読込みも別です。保存しただけでstreaming済みとはしません。

## 2. 設計開始時点の主要領域と独立利用経路の照合

以下は上記基点のsource・説明・既存確認を**読んで照合した**範囲です。表のtestは既存確認の所在であり、今回実行済みという意味ではありません。
`src/`、`tests/`は`solver/`基準です。通常入口は[solver README](../solver/README.md)、
外部比較は[外部V&V](../solver/tools/vv/README.md)にあります。

| 領域・入口 | 現行の処理・出力とコード根拠 | 例・説明・確認との対応／設計への判断 |
|---|---|---|
| 機能選択 `models` | `physics/catalog.py:ModelDescriptor, describe_models`がrevision、座標、integrator、field単位/基底/値制約を公開 | `test_model_descriptors.py`。新registryは不要。motion/queryの意味を既存descriptorへ拡張 |
| 最小例 `init` | `chamber_particles_tools/examples.py:initialize, _EXAMPLES`が五つの編集可能例を生成 | `test_input_clients.py`、`release_workflow.py`。将来も自前入力へ置換できる一巡を例にする |
| geometry/場 `inputs import-csv` | `csv_import/workflow.py:adapt_from_configuration`。mappingとCSVからstatic XY/RZ/P1 bundleとreceipt | [import説明](../solver/src/chamber_particles_tools/csv_import/README.md)。時系列・native3Dの通常readerは不足 |
| Python canonical作成 | `case_format.py:GeometryData, FieldData, DataBundle`とwriter。geometry/layout/field/sourceを表す | [case形式](../solver/docs/case_format.md)。時間配列は実装済み、XYZ/tet4は未実装 |
| realized source・surface | `source_builder/producer.py:read_csv_source, source_from_csv_bytes`。相関rowとsurface facet内位置を変換 | [source説明](../solver/src/chamber_particles_tools/source_builder/README.md)、`test_input_clients.py`。分布samplingは別producer責務 |
| case出版 `create` | `inputs.py:create_case, create_from_configuration`と`bundle_publication`。bundle/source/recipeからchecked case | own CSV→source→case→解析hitの`release_workflow.py`。新producerもここへ合流 |
| 明示cache `inputs cache` | `field_preprocessor/workflow.py:preprocess_from_configuration`。誤差・資源条件を持つ新表現とreport | `test_field_preprocessor.py`。mesh生成やfield物理変更と混ぜず、利用者が新fieldを明示選択 |
| 独立縮約電場 | `electrostatic_builder/workflow.py:check_from_configuration, build_from_configuration` | 現行static gas-only RZ/P1と固有testsを保持。case固有のcharge/ion/DEP係数再生成は別producer |
| 設定・model解決 | `case/yaml_input`、`physics/catalog/runtime/compiled`。構文、plan、同stage結線、適用域とproof | `test_physics.py`ほか独立force/charge oracle。構文・全域・point・区間証明は異なる検査 |
| 公開 `load_case/check_case` | `api.py`と`engine.py:_prepare`。同じprepareで参照・geometry・source・field・model・資源を解決 | `test_cli.py`。prepareの責務分離を設計するが第二validator・公開mutable準備APIは作らない |
| field query・時間 | `fields.py` / `field_numerics.py` / `time_grid.py:MacroGrid`。固定topology、実stage、field別knot併合 | `test_fields.py`、`test_time_dependent_field_run.py`。既存時間補間を再実装しない。static gradientの制限は残る |
| 運動・charge・noise | `integrators/stochastic`、`transport`のstage合成、accepted prefix | OU解析共分散、条件付きsplit、charge極限、integratorの既存tests。単なる配列幅変更では3D化しない |
| geometry・event・wall | `geometry/events/boundaries/topology`。first hit、同時面、残時間、RZ fold、壁応答 | 解析hit、corner、surface departure、periodic・有限接触tests。面primitiveと共通policyを分離 |
| `simulate/run`・並列 | `engine/transport/cpu/execution`。親時計、共通slab更新、共有state、私有scratch、single writer | `test_process_arrays.py`、`test_workspace_ownership.py`、public scenario。既存単一経路を維持 |
| 保存・復旧・`inspect` | `output`、`api.open_result`。final/frame/event/checkpoint、immutable context、明示全payload検証 | `test_durable_result.py`、`test_result_integrity.py`、publication tests。[result形式](../solver/docs/result_format.md) |
| 同じ母集団の選択 | `selection.py:select_result, ResultCohort`がcontext/final/IDを一度束縛 | `test_result_tools.py`。XYZでも同じcohortをanalysis/export/viewへ渡す |
| `analyze/export` | `analysis:summarize_result, export_result`。count/weight、fate、source、hit/terminal、active curve、binとCSV | 元caseを移動した`release_workflow.py:_clients_without_case`。現行第0座標binをXYZ半径へ流用しない |
| `view` | `visualization:render_result`。bounded geometry/trajectory、event・欠損でtrackを区切る | `test_result_tools.py`。表示focusと母集団filterを分離。回転表示meshをevent geometryへ逆流させない |
| COMSOL/V&V | 外部`tools/vv/comsol`のmeaning preflight、saved population、matched deterministic比較 | native schemaの二成分/RZ前提は3D時に別途更新。通常入力・coreの依存にしない |
| report・説明 | `analysis/build_report_snapshot.py`がauthority/source identityを束縛しreportが消費 | 現在のデータは過去の証拠。reportを計算GUIや新しい科学判定ownerにしない |
| 品質・配布 | `pyproject.toml`の六つのimport役割契約、Ruff/type/complexity、既存release smoke/workflow | [quality](../quality_tooling_plan.md)。内部file配置を凍結する新suiteを作らず、installed公開一巡を使う |

表の各領域は責務・入口・呼出し/受渡しを調査済みです。全source行、全model直積、全OS、全native adapterを総当たりした監査ではありません。
今回、公開計算・benchmark・native再計算・3D実行は行いません。以前の既存2D時間場や配布確認はその実行sourceの証拠であり、今回の実行に数えません。

## 3. 設計開始時点の根本原因と、維持する設計

確認できた不足と将来の拡張条件を区別します。既存利用経路に新しい数値不具合が確定したという報告ではありません。

| 観察と根拠 | 本質と影響 | 設計上の解決 |
|---|---|---|
| coreの時間配列・stage補間はあるが通常CSV入口はstaticのみ | 数値能力と利用者が自前入力を作る経路の不一致。内部Python知識が必要 | snapshot manifest→同定/正規化→既存canonical時間場→同じcase publisherを先に閉じる |
| DataBundle座標・motion・model基底が同じXY/RZ分類から決まる | field query次元と運動次元を分けられず、RZ参照XYZへboolが継ぎ足される危険 | geometry/query/basis/motion/source encodingを分離し、prepareが対応表を一度解決 |
| 四nodeの意味とlayout tag、幅2のresident/dense/resultが結合 | tet4をQ1と誤同定、入力だけ幅3でevent・再開が幅2になる危険 | 要素family・参照次元・node数・state幅を別factsにし、sourceからresultまで縦切り |
| `_prepare`がengineに、stage/proof合成がtransportにある | 時間調停と静的組立、accepted commitとstage式の変更理由が交差 | 実bodyをpreparation/dynamicsへ分離。facadeや別engineは追加しない |
| mapping/source/recipe/physicsを結ぶ複数の明示設定 | 意味は必要だが、次の入力へ何を渡すか分かりにくい | producerの完成物と次の操作を揃え、編集可能な自前入力一巡を提供。自動推測で隠さない |
| report freshnessが全体文書checkに必須 | source束縛は必要だが、設計だけの変更でもreport再出版を要求 | 将来、既存のlink/metadataとreport整合/freshnessの実行scopeを分ける。freshness自体は維持 |

一方、単一publisher、check/run同じprepare、catalog、同じserial/process slab、accepted pathからの出力、
一宣言のpersistent列、case不要のResultView/cohortは目的に合っています。これらを汎用frameworkへ置換しません。
全域prepare検査、行別stage検査、連続path区間証明は時点と保証が異なり、重複validatorとして一括撤去しません。
cache、縮約電場builder、COMSOL抽出、分布生成も異なる入力意味を持ち、万能producer/DAGへまとめません。

## 4. 設計した責務・構成と受渡し

基盤は既存XY/RZ meridionalに加え、RZ場を使うXYZ運動と、直接3D geometry/fieldを読むXYZ運動を対象にします。
各経路でstaticまたは離散時刻の背景場を扱います。以下は実装へ移す骨組み案であり、現在の2D能力・directory・実行実績ではありません。
直近の実装入口は静的RZ場＋XYZですが、それだけへ全体目標を縮めません。modeごとに別engine、writer、CLIを作りません。
数値field契約は[空間・時間場設計](../solver/docs/spacetime_field_design.md)、RZ固有の回転面・XYZ pathは
[RZ-XYZ数値設計](../solver/docs/rz_xyz_design.md)、回転source/meshは[準備設計](../solver/docs/rz_xyz_preparation.md)、
段階と受入は[implementation plan](../implementation_plan.md)が所有します。

### 移行前コードから特定した変更理由

現行2Dの正当な制限を、各所の追加flagではなく、結び付いた事実をそのownerで分離する変更へ対応付けます。

| 読み取った根拠 | 現在の結合と採用する変更 |
|---|---|
| `case_format.DataBundle.coordinate_system`、`case.MotionSpec` | geometry/layout/source/modelを共通XY/RZ座標で解釈。geometry family、field query、stored basis、motion、source位置encodingへ分離 |
| `catalog._vector_metadata`、`engine._prepare` | data座標からfield基底・model・axisを同時決定。prepareで許可組合せを一度解決し、後段が同じfactsを消費 |
| `transport._NumericStageContext.axisymmetric_rz` | meridional foldとRZ参照を同じboolで表す。閉じたmotion mapへ置換し、XYZ軸通過にfoldを使わない |
| `fields.NumericFieldContext`、`field_numerics` | layout tagを局所node数にも使う。四nodeのQ1とtet4を別familyとし、query次元・node数・workspace容量を分離 |
| `geometry.PreparedGeometry`、`events.EventGeometry` | line2、長さ、2D normal/BVH前提。planar/RZ回転面/native tri面の具体primitiveを分け、event policyは共有 |
| `cpu.PersistentParticleState`、transportのstage/replay、output | resident/exact-origin/event/checkpointは幅2、geometryからmotion推定。一宣言のstate幅・基底をallocation/context/clientまで通す |
| `engine._prepare`と`api.check_case` | 静的な能力・資源組立が親時計moduleへ集中。同じprepareとfactsを`preparation.py`へ移し、check/runが共用 |
| `transport._StageDynamics` | stage/proof結線と残時間進行が同module。前者を`dynamics.py`へ分離し、accepted commitとslab進行はtransportへ残す |
| `csv_import`の公開契約 | runtimeは時間対応だが通常importはstatic 2D。時刻付き3D入力を明示readerとして追加し、cache/coreへ隠さない |

修正済み一覧や全hard-codeの列挙ではありません。実装時は所有元から形式・呼出側・利用例・確認まで追跡します。

### 独立したfactsと対応範囲

| 事実 | 所有と受渡し |
|---|---|
| geometry | canonicalが物理領域と材料面・開口・part/boundaryを保持。field meshや表示surfaceから推測しない |
| field layout | query座標・cell/basis・association・support。geometryと別authorityだが対応条件をprepareで検査 |
| stored basis | scalar、RZ vector、Cartesian vector等。成分数とstate幅を混同しない |
| motion/state | XY、RZ meridional、XYZの基底・幅・axis policy。geometry名や配列shapeから推測しない |
| field time | field固有のsnapshot時計・補間policy・coverage。macro/観測/releaseとは別 |
| source | ID/release/物性/weightのjoint row。sampling則、位置encoding、復元後基底を区別 |
| storage/resources | 全snapshot常駐/将来window、共有/私有容量、workers。物理model・補間policyと独立 |

初回は次の閉じた経路を段階的に確認します。事実の独立化は全selectorの直積受理を意味しません。

| 経路 | geometryとfieldの初回条件 | stateと時間 |
|---|---|---|
| 既存XY / RZ meridional | 現行regular/P1/Q1とsupport制限を維持 | 幅2、static/linear-timeを維持 |
| RZ場＋XYZ | RZ geometry/layout、母線の回転面、既存support条件 | 幅3、staticの縦切り後にlinear-time |
| native 3D P1 | tet4 geometry、oriented tri3境界、同じnodes/connectivityのP1tet field | 幅3、static後に固定topology linear-time |
| native 3D regular | 上記geometryを全域で覆うregular3D boxとsupport証明 | 幅3、trilinearと時間場を別subgateで確認 |

RZ geometry＋Cartesian field、native geometry＋RZ field、fieldごとの異layoutは将来の明示組合せです。
query map・support/bounds・model対応が閉じるまで拒否します。hex/高次やsurface-only入力も一括対応にしません。

### 入力経路と生成処理

```text
RZ mesh/場 ───────────────┐
native 3D mesh/場 ────────┼→ 明示reader/正規化 → canonical geometry/layout/field
時刻付きfield series ────┘                          │
realized source CSV / 分布・放出則 → source_builder ─┤
独立field builder / 誤差条件付きcache ──────────────┤
                                                 ↓
                          inputs.create_case → load/check → 一つのcase
                                                 ↓
                        preparation → engine → 共通transport → result

形状からmeshを生成 → 明示mesh producer → canonical入力、または外部consumer
保存2D結果の回転表示 → visualization/exportのみ（新しい3D solveではない）
```

native 3DをRZ変換や回転mesh生成に経由させません。初回の通常readerは現在のCSV入口を拡張し、
XYZ node、tet4 cell、tri3 boundary、field値、明示snapshot manifestを読みます。時刻・各file/hash・node identity・
layout・単位・基底を束縛し、file名の辞書順を時計にしません。別formatは必要な具体readerだけを同canonicalへ追加します。

| 処理 | 既存ownerを活かす境界 |
|---|---|
| 読込み・正規化 | `csv_import`がfile/row、SI/frame/selection、snapshot identityを所有。native抽出は外部adapter。新3D/時系列readerは未実装 |
| source生成 | `source_builder`でrealized CSV変換と明示samplingを分離。field snapshotをrelease/占有人口へ読み替えない |
| mesh生成 | readerとは別の具体producer。RZ remesh、回転surface/volume、外部mesher等を明示。run中に生成しない |
| field生成/cache | `electrostatic_builder`等は固有producer、`field_preprocessor`は誤差条件付き表現変換。万能solver/geometry修復へ広げない |
| 出版 | `inputs.create_case`/`bundle_publication`の単一完成物出版、canonical検査・公開prepareを再利用 |
| 結果利用 | 同じResultView/cohortから解析・export・表示。元case依存、暗黙の再計算、表示meshの計算側への逆流なし |

geometry readerはcell/boundary/ID、field readerはその明示layout上の値と時計を担当します。
STLを読めても閉domainやvolume場が得られたとはしません。向き・閉包・manifoldと計算域を閉じたsurface経路、
または明示volume meshingが必要です。点群にも宣言した再構成/transferが必要で、nearest埋めをcoreのfallbackにしません。
初期frame変換はSI化と固定proper rotation/translationとし、一般affine・reflection・動くframeへ暗黙拡張しません。
source生成もRZの回転測度とnative 3Dの体積/面積測度を区別し、native密度へ`2*pi*r`を二重適用しません。
初回native経路は実現済みXYZ rowで閉じ、密度から生成する場合も同じsource_builderの明示生成処理へ接続します。

### 設計時のdirectory骨格案

次は責務から導いた移行先の案です。file名自体は実装時に判断します。現在の一覧ではなく、空moduleや未接続APIを今作る指示でもありません。
各移行で呼出側・例・確認も更新し、旧body・互換alias・空re-export facadeを残しません。

```text
solver/
  src/
    chamber_particles/
      __init__.py / __main__.py / api.py / errors.py
      case.py / yaml_input.py / case_format.py
      preparation.py          # 共通prepare、resolved facts、能力・資源
      coordinates.py          # motion/query/basis/axisの閉じた写像
      dynamics.py             # stageと区間proofのcomposition
      fields/
        runtime.py            # FieldSet、binding、packing、workspace
        spatial.py            # 具体layoutのlocate/weight/gradient dispatch
        temporal.py           # bracket、時間weight、coverage/snapshot span
        regular.py            # regular 2D/3Dの具体kernel
        simplex.py            # P1 triangle/tetrahedronの補間・conditioning
        quadrilateral.py      # 現行Q1固有のinverse-map
        intervals.py          # bounded候補と時空間primitive range
      geometry/
        runtime.py            # prepared geometry/queryの組立
        connectivity.py       # volume/面incidence、向き、part/boundary
        aabb_index.py         # 境界・体積候補索引、bounded query
        planar.py             # 既存2D line/volume
        revolved.py           # RZ母線の回転面
        surface3d.py           # tet4 domain / native tri3面
      physics/                # catalog/forces/charge/runtime/compiledを維持
      integrators.py / stochastic.py
      events.py / boundaries.py / topology.py
      sources.py / rng.py / lifecycle.py / time_grid.py
      transport.py / cpu.py / execution.py / engine.py
      output.py
    chamber_particles_tools/
      cli.py / inputs.py / bundle_publication.py / field_generation.py
      csv_import/
        workflow.py           # 既存入口、具体format選択・出版
        geometry.py           # 2D/3D topology・boundary/ID読込み
        field_series.py       # static/離散時刻の値とsnapshot identity
        normalization.py      # 単位・frame・selectionの明示変換
      source_builder/
        producer.py           # realized CSV/joint row変換
        distributions.py      # 分布からrealize。coreでsamplingしない
      field_preprocessor/ / electrostatic_builder/
      selection.py / analysis/ / visualization/
  tests/
    verification/             # 要素/時間/基底/force/event/OUの独立reference
    scenarios/                # RZ→XYZ、native XYZ、static/transientの公開一巡
    performance/              # 科学条件・memory・I/Oを保持した計測
    release_smoke.py / release_workflow.py
  tools/vv/                   # native adapter・外部比較
```

`fields.py`/`field_numerics.py`は実移行時にfield packageへ置換します。`spatial.py`は薄い引数中継でなく固定numeric dispatch、
`runtime.py`はprepare/binding/workspace/sampling compositionを持ちます。geometryのrobust predicate/topologyとfieldの
conditioned inverse-mapは似た式だけで汎用elementsへ統一せず、geometry面candidateとfield cell ownerの索引も役割を保ちます。

`preparation.py`へは既存`_prepare`、PreparedRun/RunFacts、関連prepare検査・容量組立を移します。
engineへの逆importを作らず、APIとengineが同factoryを呼びます。mutableな公開prepare APIは追加しません。
`dynamics.py`は現在transportのstage callback・certificate結線を移す先で、physicsへfield依存を、integratorへgeometry/event依存を持ち込みません。
transportはslab更新、release後開始、accepted prefix/応答commit、残時間を維持します。
exact/curved/OUの固有workは共通stage/response/recordingを消費するspecializationです。engine/cpu/execution/outputの一括package化や
serial/process別solverは不要です。import契約も実際のowner移動に合わせて更新します。

条件付き追加は、consumerが必要な具体的mesh producerと、全snapshot常駐が容量を満たさない時の`field_storage.py`です。
前者は準備/3D数値設計、後者のread-only I/O・global検証は空間・時間場設計へ従います。
field kernelへfile handleを渡さず、親barrierと既存executionが検証済みwindowを共有します。
外部format reader、hex、moving geometry等のstubを将来用に先行配置しません。

### 一つのstageとaccepted intervalの受渡し

1. preparationがgeometry、field layout/basis/time、motion map、source、model/method、容量を解決する。
2. dynamicsが実stage状態・時刻を受け、coordinatesがfield query位置を作る。
3. fieldsがspatial owner/weightとfield固有bracketを解決し、値・support・数値statusを返す。
4. coordinatesがvector等をmotion基底へ写し、physicsが同stage速度・Zでdrag、加算加速度、G/J、noiseを返す。
5. integratorがproposal/dense stateを作り、dynamics/fields/physicsの区間boundでsupport/適用域を確認する。
6. geometryの具体面primitiveと共通eventsがearliest hit・同時incidentを求め、boundariesが応答する。
7. transportがaccepted prefixをcommitして残時間を進め、engine/outputがaccepted pathから観測・保存する。

native tri3のpoint hitでは、直線なら面到達とbarycentric範囲、一定加速度なら面への二次根を用い、曲線では区間包絡と局在を使います。
edge/vertexの全incident面を保持し、同じ物理面のtriangle分割対角を二つのinteractionとして処理しません。
球の有限接触はface/edge/vertexの追加証明を持つ別の対応であり、AABBを半径分膨張しただけでは完成しません。

macro/knot、粒子root、event細分、release、観測は別の時計です。時間補間をintegrator/engineごとに実装しません。
処理の独立化は物理的なoperator splitではありません。運動とZ、fieldと全force/rateは同じstageの状態・時刻を使い、
個別moduleが先にstateを更新して隣の処理へ渡す経路を作りません。
補間primitiveからの物理演算と、非線形な派生場のsnapshot補間は一般に異なります。例として補間Eからのgrad(E²)と
保存grad(E²)の時間補間を同値とみなさず、static gradient APIや依存hashだけでexact stage評価と認定しません。

### source・state・結果と容量

source位置encodingはline2のλ、回転line2のλ＋実現theta、native tri3の二自由度barycentricを区別します。
復元後基底は別の事実です。coreはsamplingせず、ID/release/物性/weightのjoint rowを一度復元します。
resident、exact origin、stage/dense、残時間、replay、final/frame/probe、checkpointを同じstate幅へ結線します。
RZ参照buffer幅2、XYZ state幅3、regular3D weight8は別の容量で、全体を1.5倍とは見積もりません。

result contextはgeometry family・motion基底/幅・axis意味を明示し、元caseなしのXYZ export/3D表示/投影を提供します。
native XYZの半径・方位集計には基準軸を明示し、x列をrと推測しません。現在の2Dも同じ新形式で表し、
版番号は実装時の各ownerが決めます。旧reader・checkpoint migration・sidecarを併存させません。
背景fieldや全初期sourceをcontextへ複製せず、contextだけで再計算可能とも称しません。

容量はcanonical入力、索引、全snapshot/将来window、resident、私有stage/proof/split、replay、IPC、writerと同時live峰値から計画します。
worker数/出力頻度でmodel/RNG/eventを変えません。将来windowにも未読区間のfinite/制約/global extrema/hashを含む全体検証が必要です。

### 保存結果から分布の時間変化を作る

同じ`ResultCohort`と要求clockを束縛し、`ResultView.iter_frames`から時刻ごとのlifecycleと位置を集計します。
active、stuckを含む占有、pending、terminalのどれを数えるかを明示し、保存frameへ繰り返し現れるstuck座標を新しいcaptureとして数えません。
新規capture rate・累積captureはevent/terminal時刻、occupancyはその時刻の状態を使う別の量です。
未保存時刻のoccupancyを近接frameから作るなら表示上の近似とcoverageを示し、保存されていないhit/軌道を生成しません。

XYZの直方binは`Δx Δy Δz`、軸対称の全周annulusは`π(ro²-ri²) Δz`、sectorは
`Δθ (ro²-ri²) Δz / 2`が単純な空間測度です。ただし固体・穴・部分gasを含むbinを全体積で割るか、
実際の計算域との交差体積で割るかを利用者へ明示します。粗いbinへ収まることだけで実gas体積と同じとはしません。
表示のcount、weight合計、数密度、面積・時間で規格化したfluxにはそれぞれ量名・単位・分母を付けます。
native XYZの円筒集計は基準軸を選択し、RZ表示だけで分布を軸対称に平均したと扱いません。
集計はresult consumerの責務で、背景field時間補間やsource再sampling、engineの新しい時間loopを持ち込みません。

### 作る・残す・統合する・撤去する対象

以下は将来の実装対象です。今回これらを作成・移動・削除していません。

| 処置 | 対象と判断理由 | 同時に整合させる影響先 |
|---|---|---|
| 残す | API四操作、単一publisher/catalog/engine、MacroGrid、共通slab、single writer、ResultView/cohort | 各modeを既存入口へ追加し、別3D client/engineを作らない |
| 分離する | engineの既存prepare body、transportのstage/proof合成、fieldの空間/時間評価、geometryの具体primitive | 呼出側、型、import役割契約、独立oracleへの接続。移動前のbodyやre-export facadeは撤去 |
| 追加する | 時系列manifest reader、XYZ/tet4/tri3とregular3D kernel、XYZ surface encoding/state、必要な3D物理 | canonical/settings/descriptorからstage/event/result、例・installed公開一巡まで縦切り |
| 追加する | 分布/放出則の明示producer、結果のXYZ・時間分布consumer、回転表示/交換mesh | 生成identity/測度/weight、同じpublisher/cohort、表示と計算の識別 |
| 統合する | 重複しているactive-index構造検査 | state/checkpoint ownerへ一度置き、lifecycle/cursor等の別事実は維持 |
| 置換後に撤去する | 座標一分類からmotionを推定する枝、layout tag=node数、幅2前提、置換された形式reader/専用caller | 全対応2Dも新しい明示factsで表す。native観測・参照・過去結果は削除しない |
| 条件がある時だけ作る | 具体mesh producer、全snapshotを超えるstorage window、追加format reader | 実consumerと精度/容量条件がある時に導入。空module・汎用DAG・backend registryを先行しない |

### 追加・拡張・削減の変更単位

| 変更 | 変わるownerと受渡し | 維持するもの |
|---|---|---|
| 同categoryのmodel | catalogのfield/motion能力、point/bounds、runtime/compiled、独立oracle | 既存state/path/integratorで表せる場合、親時計、reader、worker/writer、engine |
| 新category | 合成順・stage/proof、適用域、説明・容量。新state/methodが必要かも判断 | 同じ状態で表せる力に不要な永続列を追加せず、第二engineを作らない |
| 新state | 初期値からstage/dense/event、永続列、説明・容量までの縦切り | 既存の同stage連成を使い、charge専用subcycle等を作らない |
| 空間element/geometry | canonical、spatial kernel、condition/support/bounds、topology/面primitive、source/context | 時間補間、XYZ状態、共通earliest-hit policy |
| 時間方式 | time契約、temporal評価、区間bound、knot/片側値、入力/resume identity | 空間要素、壁law、単一scheduler |
| source/外部format | 具体client、realized表現・provenance、単一publisher | core sampling/新run形式を追加しない |
| storage/並列 | span取得・検証・pin、既存barrier/共有入力、容量 | 補間policy、RNG、accepted path/公開順 |
| 機能削減 | selector/binding/proof、scratch、形式・caller・例・確認・説明を同時撤去 | 有効な独立reference・native観測を保持 |

既存verification/scenario/releaseを必要な公開経路へ拡張します。内部file名を固定する広域契約suite、汎用変換DAG、plugin/DI、autotunerは作りません。
新directory、作成したtest、少数の成功例を全組合せの科学的資格としません。

## 5. 具体例で追う追加・削減

以下は変更箇所を特定する設計例です。磁場の追加や例題削除を今回の必須機能へ加える指示ではありません。
責務分離の有効性は「engineを触らない」という標語だけでなく、stage/proof/結果まで閉じるかで判断します。

### 同じ区分の別model：熱泳動のTalbotとWaldmann–Gallis

両modelは現行に存在します。`physics/catalog.py`のdescriptor・resolved plan・parameter解決・neutral背景の適合条件、
`forces.py`の独立式、`compiled.py`のnumeric binding、`runtime.py`のstage/適用域/global・local boundsが変更単位です。
TalbotのgradT・粘性・密度・熱伝導率と、Waldmann–Gallisのheat flux・分子物性を同名fieldへ読み替えません。
producerは必要primitiveとprovenanceを用意し、catalogから必要入力・対応範囲が分かるようにします。

`test_thermophoresis.py`、`test_talbot_saffman.py`の独立式と`test_thermophoresis_run.py`の公開収束・XY/RZ stage検査が結線を確かめます。
新modelも既存state/path/integratorで表せる場合は、source、保存形式、scheduler、worker、writerを変更しません。
その前提が満たせない場合は、新state/積分の変更として明示します。engineへのmodel名分岐で補いません。

### 新しい区分の例：XYZの磁気Lorentz力

設計のstress testとして、`B [T]`の基底・support・時刻をcanonical fieldへ持たせ、同stageの`q=eZ`と速度から
`a=(q/m) v×B`を評価する場合を考えます。descriptor/PhysicsPlan、required role、compiled stage binding、
全forceのbounds/適用域とconstant証明coverageが変わります。uniform Bでも速度依存なのでconstant accelerationではありません。
新category一覧を重複定義せず、現行catalogの導出経路を使います。

XYZ RK4はdense/event enclosureがこの速度依存力を包絡できた時の候補です。登録だけで対応済みにしません。
Boris法が必要ならcharge/drag/noise/壁/残時間を含む別のmethod設計が必要です。
粒子resident列にB専用stateは不要で、source/親時計/writerも磁場専用分岐を持ちません。
必要な参照はuniform B中のhelix、電荷符号、energy、回転共変、charge連成、dt収束、hit/残時間です。
これは未採用の機能例で、対象method・bounds・精度budgetは実装前に判断します。

### 機能削減の例：`xy-time-field`例題だけを減らす

仮に教材例だけを削減する場合、`examples.py:_EXAMPLES`からentryを除き、専用generatorが他に使われない時だけ撤去します。
CLI choices、`test_input_clients.py`、release workflowは既存`EXAMPLE_NAMES`を消費します。
READMEの例表とreport producerの「Five editable installed examples」という現在は正しい表示も、将来の変更時に合わせます。
現在この例を削除する理由は確認されていません。

時間場機能を残すならcanonical時刻列、temporal kernel、MacroGrid、stage評価、`test_time_dependent_field_run.py`、
解析時変場の公開確認を消してはいけません。教材の削減と物理能力の削減を区別します。
過去の実行receipt・native観測は書き換えません。機能そのものを廃止する時はselector、binding/proof、scratch、caller、例、説明まで同時に整理します。

## 6. 検証・診断・契約の再構成方針

今回は仕組みを変更せず、必要な性質と実際の既存検査を対応付けました。
sourceのASTや`inspect.getsource`、`__module__`で配置を固定する広域testは、読んだ範囲で確認されませんでした。
private importだけを理由に「古い内部構造を固定するtest」とは判断しません。

| 対象と根拠 | 将来の処置 | 守る性質 |
|---|---|---|
| `test_workspace_ownership.py` | 維持しowner移動時に接続更新。path種類の検査と容量を必要なら分ける | 実allocation root、alias、worker私有、同時live Brownian bankを独立に数える。planner自身の式を再assertするだけにしない |
| `test_process_arrays.py` | 維持しXYZ配列へ展開 | 共有mutation、私有copy、strided/negative/empty/readonly view、失敗後cleanup |
| catalog/physics/OU/event tests | 維持し対応modeだけ追加 | metadata→runtime意味、独立式、full covariance、parent再合成、解析hit・保存則 |
| result integrity/publication/performance tests | 維持 | payload roster、重複key、欠損/余分file、path escape/hash、原子的公開、失敗時の観測と元結果保持 |
| active-index検査 | 既存state/checkpoint ownerへ構造検査を統合する候補 | `output._validate_checkpoint_active_index`と`engine._restore_active_index`のdtype/shape/整列/一意/範囲。engine固有のlifecycle一致・release/output cursor検査は維持 |
| import-linterの六つの役割契約 | 実owner移動に合わせてpathを更新 | core→client禁止、executionに第二engineを持ち込まない。pytestへ重複輸入しない |
| complexity check | 現行workflowを維持 | CC閾値のためだけの引数中継・空wrapperにしない。独立した変更理由で分割する |
| field cacheの時間診断 | 現行区分を維持 | NOT_REQUESTED/RESOURCE_LIMITED/EVALUATEDと元連続時間のNOT_TESTEDを区別。診断資源不足だけで妥当なcacheを拒否しない |
| documentation/report check | 既存関数をscope別に実行できる整理を将来行う | link/skill、query/source整合、current freshnessを区別。freshness失敗は消さずumbrellaも残す |

dataclassの全field比較、stage時刻・必要call数の検査は、完全record・method・failure隔離の性質を確かめる場合があります。
移動に応じたimport更新と、科学的性質の削除を混同しません。診断を増やす場合も既存failure/status/capacity reportへ接続し、第二trace体系は作りません。

### 実装後に必要な確認と判定

1. 自前CSV/seriesからcanonical・source・caseを作り、公開API/唯一CLIでcheck/run/resumeし、元caseなしでanalyze/export/viewする。
   RZ-XYZとnative3Dは別入力、共通publisher以下は同じ経路とする。installed wheelでcheckout依存を検出する。
2. 空間はaffine P1tet、trilinear regular3D、条件数/退化/overlap/欠損外面、回転基底/軸正則性、support内外を独立確認する。
   時間は非uniform knot、field別時計、静的極限、範囲外拒否、解析時変場、knot中のhit/残時間/再開を確認する。
3. first hitはplane/cylinder/cone/native triangle、grazing・edge/corner・multiple hit、surface departure、有限depth OUを別に扱う。
   物理速度と数値dense位置の微分が違う場合も、同じproposalの契約へ沿わせる。
4. sourceは測度、joint law、ID/親子、weight合計、時刻分布を検査し、表示コピーを独立粒子と数えない。
   状態・出力・checkpointと資源は幅3、query幅2、要素8weight等を別に数え、worker/slab/出力/resumeで科学payloadを確認する。
5. particle dt、field mesh/transfer、入力snapshot間隔、event局在、Brownian base/adaptive depth、ensemble/referenceを別軸で評価する。
   誤差budgetと失敗・coverageを事前に定め、既存出力一致だけで精度を判断しない。
6. 確率native比較はsource/停止先/時刻/occupancy/速度/chargeの分布と不確かさで実用性を判断する。
   同一乱数pathの一致を要求せず、独立pathの粒子別RMSを収束精度としない。用途上のbudget内で安定しcoverageが説明できることを条件にする。

## 7. 実装順序と、閉じるべき判断

詳細な物理移行・工程表の正本は[実装計画](../implementation_plan.md)です。本書は依存と公開完了を対応させます。
C0のfacts/prepare/stage整理→C1の通常時間入力→C2の静的RZ-XYZを最初の利用可能な縦切りとします。
C3のnative tet4/P1tetは同じXYZ状態基盤へ入り、C4でregular3Dと各XYZ経路のlinear-timeを確認します。
C5で用途に必要なcontinuous charge、3D OU、確率壁と各forceを閉じます。C2決定論的成功をC5の代用にしません。
共有受渡しが固まればC2の後続物理とC3の入力/要素は並行化でき、RZ経路だけを完成させて全体完了とはしません。

| 公開する利用経路 | 完了に含める入口から結果まで | 対応工程 |
|---|---|---|
| 自前RZ場＋XYZ realized源 | 方位・速度仮定、model対応表示、同prepare、回転面hit/残時間、XYZ保存、RZ投影/sector、case不要のconsumer | C0/C2、必要物理はC5 |
| density/fluxからsource | 入力意味・測度・joint law・epoch、生成receipt、同じrealized sourceとpublisher、weightを保つ解析 | source producerをC2/C3へ接続 |
| 自前native3D | tet/face/ID/field読込み、containment、P1tet、face源、三成分計算・face event、export/view/checkpoint | C0/C3、必要物理はC5 |
| 離散背景場series | manifest・time/layout照合、canonical、coverage/knot check、実stage・hit時刻、再開・時間分布 | C1/C4 |
| 保存結果の時間分布 | bound cohort、時刻別status/分母、captureとoccupancyの区別、geometry/volumeの意味を持つbin、CSV/図 | 各modeのresult consumerと同時 |
| 回転表示・外部mesh | 元結果/元facet/weightへの対応、表示角度精度、計算用ではない明示、外部consumer適合 | 入力準備設計。回転volumeは必要consumerがある時 |

数値のroot/condition/tolerance・容量の具体値、schema版番号、3Dのend-to-end性能budgetは、実装前に対象scaleとoracleから決めます。
これは未知の結果を先に埋める理由ではありません。細部を実装時に定量化することと、responsibilityや初回受理範囲が未定なことを区別します。

初回は静止conforming tet4＋外面tri3、同じP1tet場、非負P1/constantのsource則、区分線形時間、全snapshot常駐に閉じます。
surface-only/STL、hex/高次、異mesh/異layout、moving geometry、異方性tensorや速度・追加state依存等の非線形noise、窓storage、3D finite contact/periodicは、
必要性と固有のsupport/bounds/consumerが閉じる時に追加します。readerが値を読めるだけで受理しません。
後続の3D OUでは、既存methodと同様に位置・時刻で変わる等方scalar係数をmidpointで凍結する対応を含めます。
それを一般state-dependent SDEのstrong orderや連続OUのexact first-passageの保証へ広げません。
swirl、3D lift等は必要な式・軸正則性・boundsを別に導出し、現在の2Dモデル名を流用しません。

### 未確定事項と再開条件

実際の3D入力format（CSV以外）、代表mesh/粒子数、必要なsnapshot量・速度、対象の観測精度は利用caseで確定します。
具体consumerのないmesher/backendを選ぶ必要はなく、native tet4/CSVの初回経路はそれらを待たず実装できます。
3D native比較には対応するnative geometry/field/source・結果schemaと観測条件が必要です。
現在の保存二成分結果から未保存3D履歴を作りません。新規native抽出/実験値がない範囲の資格は、独立解析例とは別に未認定のまま残します。

## 8. 独立レビューと今回の確認記録

利用者・実装者・科学評価者の独立読取りを実施し、以下を設計へ反映しました。
各担当の報告だけで全体認定せず、統合後に入口→state/stage→event→result、追加/削減、現行/未実装の区別を照合しました。

| 観点 | 根拠のある指摘 | 解決先 |
|---|---|---|
| 利用者 | 時間補間の存在だけでは自前snapshotの通常入力を完了できない | §2/3/7のCSV系列→publisher→公開一巡、実装計画C1 |
| 利用者 | 能力情報は既存catalogにある。第二registryは重複 | §3/4。query/motionの意味を同ownerへ追加 |
| 利用者 | RZ-XYZ、native3D、時間入力、表示だけの回転を独立に完了させる必要 | §7の公開利用経路と結果条件 |
| 実装者 | prepare/stageの実body移動は妥当だがgeometryと補間の万能要素化は不要 | §4。robust topologyとconditioned interpolation、索引容量を区別 |
| 実装者 | private testを一括撤去せず、実allocation/atomic/integrityを残す | §6。小さいactive-index構造検査だけ統合候補 |
| 実装者・統合後 | 「同categoryならengineを変更しない」という無条件な旧説明と、category/stateの混同 | 現行architectureと§4を既存state/path/methodで表せる場合に限定し、新categoryと新stateの変更を分離 |
| 科学 | positive Jacobianだけではnative domainのcoverage/nonoverlapを保証しない | 場設計のtet/外面incidence・一回coverage・非overlap条件 |
| 科学 | native density生成の測度と初期受理familyを閉じる | 入力準備設計のP1tet/P1tri/constant、積分・sampling・weight |
| 科学 | primitiveからstage生成する量と独立prescribed係数の時間補間は異なる | 場設計の派生量選択とbounds。hashやstatic gradientで同値としない |
| 科学・統合後 | state-dependent noise一括除外では既存midpoint-OUの位置/時刻依存係数まで除外と読める | §7で等方scalarのmidpoint凍結と、追加の非線形SDEを分離 |

設計文書と短いAGENTS目的・基準だけを更新しました。開始時点の全tracked fileのbyte hashをlocal監査用baselineへ保全し、
対象外が不変であることを比較しました。reportの`data.json`には開始前の変更があり、今回の変更には含めていません。

| 今回実際に行った確認 | 結果と範囲 |
|---|---|
| 既存`check_markdown`と`check_skill`の対象限定実行 | maintained文書・本設計記録を含む48文書、4 skillsのlocal path/fragment・metadataにエラーなし。新checkerは作成していない |
| `uv run --locked pytest tests/verification/test_documentation.py -q` | 5 passed、0.92 s。文書検査の単体動作で、数値solverのtestではない |
| `uv run --locked python scripts/check_documentation.py` | exit 1。AGENTS/README/product/architecture/implementation planの5 authority hash drift。全体gateは成功していない |
| 開始時点の1600 tracked fileとのbyte比較 | 変更は上記5つの文書のみ。欠落0、対象外変更0、report dataは開始時点と同一。別途、本設計記録と3詳細設計を編集 |
| 統合後の独立レビュー | 利用者・実装者・科学評価者の三観点を完了。上表の必須修正を反映・再確認し、必須指摘の残りなし |

全体文書gateの失敗は隠していません。現行checkerはMarkdown/skill確認に加え、reportがcurrent authorityへ一致することを必須にしています。
今回report再出版は対象外なので、freshnessを緩和したりhashだけを差し替えたりせず、link/metadataの確認範囲を明示しました。
次にreportを現行化する作業では、更新した設計記録も説明対象として選び、authority/source/queryと表示の整合を同時に確認する必要があります。
これは今回の設計内容の外部阻害条件ではなく、reportが今回の設計変更をまだ説明していないという制限です。

ローカルの監査用記録は`solver/.artifacts/design_goal_20261125_01/`のbaseline、scoped documentation、scope preservationです。
cloneへ同梱する実行証拠ではなく、上表が今回の確認範囲を説明します。公開計算、数値/性能suite、COMSOL、3D実行、UI表示は未実行です。
全model・全OS・全形式の資格をこの文書の完成から認定しません。

### 要求に対する完了照合

| 要求 | この設計で閉じた内容 | 後続実装と区別する範囲 |
|---|---|---|
| 利用目的・必須機能 | §1の利用者/入力/選択/成果、RZ-XYZ/native3D/timeの全体目標 | 新機能は現在未実装 |
| 全主要領域と独立経路 | §2の公開入口・登録・処理・状態・結果・例・説明・既存確認の対応 | 全行/全直積の実行監査ではない |
| 実際の課題と根因 | §3/4の時間入力の継ぎ目、座標・要素・幅・prepare/stage責務の結合 | 2D数値不具合を根拠なく断定しない |
| 入出力・状態と連成 | §4のfacts、stage/interval、source、persistent列、結果、容量 | 詳細式とoracleは三詳細設計へ分担 |
| 3D/時間の固有処理 | 回転面/native面、tet/regular、axis/basis、time/派生量、分布sampling、mesh用途 | moving mesh等の条件付き対応を自動受理しない |
| 追加/削減の波及 | §5の実在熱泳動model、未採用磁気例、例題のみの削減例 | 機能追加/削除そのものは未実施 |
| 検証仕組みも評価 | §6の維持/統合/置換候補と、利用上・科学上の判定 | source構造を固定する新suiteを増やさない |
| 作る/残す/統合/撤去 | §4の対象表、§6の具体的な小さい重複 | 実装や保存証拠の削除は行わない |
| 順序・未確定・再開 | §7、実装計画C0–C5、個々の公開経路の完了条件 | 数値budget/実測/native入力は各工程で確定 |
| 独立レビュー・安定方針 | §8の指摘解決と再確認、AGENTSの短い目的/判断基準 | 未来のfile名やAPIを現行義務へ固定しない |
| 設計限定の保全と確認 | 上表のbyte比較・文書確認・未実行の明示 | reportのcurrent freshnessは未達と明記 |
