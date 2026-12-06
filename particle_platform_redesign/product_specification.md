# 粒子輸送基盤の製品仕様

## 目的と成功条件

外部の場、静止形状、実現粒子源から、チャンバー内の粒子位置・速度・電荷と境界eventを計算します。
利用者が機能を選び、自分の入力を準備し、検査・実行・結果の解釈と再利用までCLIとPythonで進められることが製品要件です。
0.5.0はalphaです。通常の入力作成・解析・表示は計算coreと同じwheelに収録します。

優先順位は、物理・数値の説明可能性、一つの事実の所有者、10⁴〜10⁶粒子に対する容量と効率、利用・変更の容易さです。
COMSOLとの対応は外部検証の一つであり、物理的正しさそのものや通常の実行前提にはしません。

成功には、入力・model・単位・数値条件・identity・failure/coverageを追跡できることが必要です。
独立referenceと収束確認で計算を説明し、同じ科学条件のend-to-end時間とmemoryを測ります。
出力頻度、slab、worker数、resumeで科学identityを変えません。

## 現在提供する範囲

対応の詳細と拒否条件は[support and errors](solver/docs/support_and_errors.md)、選択modelは[physics models](solver/docs/physics_models.md)を参照します。
下表は提供範囲であり、selectorの全直積や任意の用途精度を保証する一覧ではありません。

| 領域 | 現行の能力 |
|---|---|
| 利用経路 | 同じCLI/Pythonで入力作成、load/check/run、結果のinspect/analyze/export/view |
| 座標・形状 | Cartesian XY、RZ meridional、静的RZ場を参照するXYZ運動。静止2D volume/line2とその解析的回転面。axis foldはmeridionalだけ |
| 背景場 | regular/P1/Q1。既存2Dはstatic/固定topology線形時間snapshot、XYZは静的no-swirl profile。実stageで評価 |
| 粒子源 | realized internal/surface、固定ID/release、独立物性・weight意味。XYZ surfaceはfacet/parameter/方位を位置authorityとする |
| 物理 | catalogにある固定/連続帯電、drag、電気力、重力・浮力、熱泳動、ion drag、DEP、lift、Brownian、明示reference係数 |
| 積分とevent | 厳密退化形、固定RK4、指数midpoint、対応joint OU、first hit、同時facet、axis、壁応答と残時間 |
| 接触とtopology | 2Dの独立接触半径・center/surface・静的XY translation periodic。XYZは接触半径0とparticle_center、回転面法線による壁応答・半球散乱 |
| 実行 | resident particle state、bounded scratch、既定1/明示複数process、単一engine・single writer・毎macro同期 |
| 保存と再利用 | accepted prefix、release/boundary/failure、final、frame/probe、checkpoint/resume、state幅と基底を保持するimmutable context。元case不要のXYZ/RZ/方位別集計・export/view |
| 入力client | XY/RZ CSV変換、source/case出版、RZ体積・表面・放出rateからのsource生成、親子weightを保持する方位展開、表示・交換surface mesh、誤差条件付きcache、gas-only RZ/P1縮約電場 |

`check`は`run`と同じ準備を行い、対応条件・support・源・境界・資源を調べます。workerやwriter、粒子更新は開始しません。
検査成功と用途精度の認定は別です。値のclamp、別式、最近傍、欠損ゼロで未対応や失敗を隠しません。
公開操作・入力の作成・結果の再利用は[利用ガイド](solver/README.md)が所有します。
通常CSV入口はfield別の明示snapshot列を読み、strictなID/座標/単位/基底/時計と同一bytesのhashを束縛します。
時間補間は既存coreが実stageで行い、sourceのrelease時刻やweightをsnapshot数で増やしません。
現在の責務再構成と公開経路の確認範囲は[既存計算の再構成記録](solver/evidence/restructure_existing_2026_11_25/README.md)を参照してください。

## 量と結果の意味

慣性mass、drag径、電気半径、接触半径、排除体積、weightは独立したauthorityです。
源分布は入力clientまたは外部でrealizeし、coreは再samplingしません。固定IDとcompact indexを混同しません。
drag緩和、加算加速度、電荷rate/Jacobian、noiseは異なる役割を持ち、実stageで連成します。

first hit、terminal capture、全interaction、保存時刻のoccupancy、計算粒子数、weight合計、物理flux/質量を区別します。
数値的なstick/holdは物理付着の認定ではありません。確率比較は目的に合う母集団・分布・不確かさで判断します。
prescribed数学referenceの再現を、物理modelの適用域認証や実験validationへ広げません。

保存結果のcontextはgeometryと解釈情報を保持し、元caseなしの解析・表示に使います。
背景fieldや完全な初期sourceを複製せず、contextだけで再計算可能とはしません。
現行の入力・結果・checkpoint形式は[case format](solver/docs/case_format.md)と[result format](solver/docs/result_format.md)が所有し、旧reader/migrationは併存させません。

## 採用した拡張方向と未実装の境界

### 基盤全体の目標：軸対称・直接3D・離散時間場（未実装部分を含む）

採用する骨格は、既存2D、RZ背景場を参照するXYZ運動、直接3D geometry/fieldを読むXYZ運動を、同じ公開入口とengineへ接続するものです。
空間のgeometry/layout、値の格納基底、粒子state、field固有の時刻列と補間、sourceの発生schedule、値の保持方法を分離します。
直接3D入力をRZ変換に経由させず、固定topologyの離散snapshotを粒子の実stage位置・時刻で評価します。
既存2Dの線形時間場と通常時系列入力、静的RZ＋XYZのstate/結果を再利用し、直接3D補間/幾何とXYZ時間場の縦切りへつなぎます。

直接3Dの最初の形はtet4 volume・oriented tri3 boundaryと一致するP1tet場です。
regular3D場は別のsupport確認として追加します。geometryとfieldのauthorityを分けても、任意の異meshや全model組合せを自動受理しません。
3D座標・値・時刻を読み込むことと、要素/物理/積分/eventの対応・用途精度を確認することは別です。
濃度snapshotの補間だけで各粒子の軌道や速度を復元せず、背景場・source rate・occupancyの意味も区別します。

未実装の責務・directory案は[基盤設計記録](reviews/foundation_spacetime_design_2026-11-25.md)、時空間補間・clock・派生量・storageの数値契約は
[空間・時間場設計](solver/docs/spacetime_field_design.md)、工程と完成証拠はimplementation planへ統合します。
ここでの確定は目的と設計方針であり、3D実装・新しい時間方式・新directoryの作成完了を意味しません。

### 静的な軸対称場での3D粒子運動

現在の`axisymmetric_rz_xyz`は、静止したRZ断面形状と静的な軸対称背景場を再利用し、粒子の位置・速度をCartesian XYZで解きます。
利用者が自分のRZ入力とXYZ初期状態を渡し、検査・計算・再開から、軌道・到達先・到達時間・分布の解釈まで進めることをゴールとします。
場と形状の軸対称性は、各粒子の方位角・方位速度や粒子源の方位分布を固定する条件ではありません。
2D軌道の回転表示とは区別し、方位速度を持つ運動と回転面へのfirst hitを計算します。

固定/連続帯電、no-swirl電場、軸重力、線形friction、対応する熱泳動・ion/DEP/liftと三成分joint OUを同じstageへ結線します。
point contact、決定論的壁と確率stick/立体角一様半球散乱を提供し、各modelの対応motionは公開catalogとprepareが所有します。
同名の既存2D model全ての3D対応を意味しません。実装、解析・公開経路の確認、A/Pとの対応問題の比較、
用途ごとの数値資格は別の根拠で判断し、[実装・確認記録](solver/evidence/rz_xyz_2026_11_26/README.md)へたどれます。

静的背景でも粒子の占有分布と捕集は時間変化します。時刻別occupancy、累積捕集、方位sector、wafer等の面積を使う集計は
静的XYZの結果利用に含めます。連続放出後の定常粒子人口は、rate・sink・過渡除外・収支と統計安定性を別途確認する主張です。
最初のno-swirl profileの実用完成は、選んだ用途の物理・壁と、入力生成から保存結果の利用まで閉じた時点とします。
背景の方位流は別profileとして対応を追加し、no-swirl完了を一般の軸対称vector対応とは扱いません。

初期対象ではfield/geometryを3D格子へ複製せず、完全3D mesh、非軸対称場、方位流、有限半径接触、移動形状、
周期境界、非線形noise、二方向連成は別の条件を持つ拡張とします。既存2Dの機能を同じ名前だけで3D対応済みにしません。
既存の時間付き場の時計・補間は保持し、静的XYZ経路の確認後に時間依存RZ場との組合せを評価します。
この順序は、既存2D時間依存機能の再実装や、将来の完全3Dを初期工程へ含めることを要求しません。
完全3D入力とその時間場も上記の基盤目標に含み、初回RZ到達点の完成を全体の完成とはしません。

採用する数理・幾何・受入条件は[3D数値設計](solver/docs/rz_xyz_design.md)、moduleへの接続は
[architecture](architecture_proposal.md)、段階ごとの完了条件と残件は[implementation plan](implementation_plan.md)が所有します。
実装したprofileと未実装の直接3D・時間場を区別し、全体基盤の完成や装置予測の認定とは扱いません。

入力側でも、2D背景場の回転参照、密度からの粒子生成、既存粒子rowの方位展開、保存軌道の回転表示を区別します。
計算用RZ mesh、表示・交換用の回転surface mesh、条件付きの完全3D volume meshは別の成果物です。
生成する測度・weight・IDと各meshの用途・受理条件は[3D入力準備設計](solver/docs/rz_xyz_preparation.md)に従います。
表示コピーや外部mesh exportを、XYZ軌道の新しい計算結果や現在実行可能なcaseとして扱いません。

3D粒子運動とgas interactionの拡張方針は[implementation plan](implementation_plan.md)へ引き継ぎます。
RZ場を参照するXYZ粒子と完全3D meshは異なる実装です。有限速度の平均dragと独立collision oracleがあることは、
非線形noise/SDEや粒子熱状態の輸送接続が完了したことを意味しません。
既存の線形時間場、連成帯電、joint OU、有限半径接触、process実行は実装済み能力として維持します。

coreの責務に、COMSOL UI、流体・伝熱・詳細plasmaの再計算、任意CAD修復、二方向連成、粒子間衝突を含めません。
3Dや全材料電場等の未実装項目、用途ごとの数値資格、源rate/weight・surface physics・実験比較の不足は、それぞれ別の残件です。
既存reportは説明clientであり、新しい計算GUIではありません。

## 文書と証拠

責務・依存は[architecture](architecture_proposal.md)、変更と確認は[quality tooling](quality_tooling_plan.md)、
式・methodはsolver/docs、外部比較は[V&V methodology](vv_methodology.md)が所有します。
過去の採否は[判断履歴](solver/docs/decisions.md)、実行sourceと観測値は各receiptに保持します。
以前のPASSを現行sourceや別modelへ付け替えず、文書の変更だけで実装・数値・物理の資格を更新しません。
