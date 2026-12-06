# 採用した拡張と未完の作業

本書は現在残る実装・評価を、その着手条件と完了証拠へ対応付けます。
完了済み工程の再実装手順や、過去レビューの不具合一覧ではありません。
現在の提供範囲は[製品仕様](product_specification.md)、変更が通るmoduleと受渡しは[architecture](architecture_proposal.md)、
作業手順と実行確認は[quality tooling](quality_tooling_plan.md)を参照します。

## 採用済みの拡張方針と現在位置

次の方針を保持します。実装済みのprofileと未実装拡張、実行・精度・配布の確認を区別します。

| 拡張 | 現在あるもの／不足 | 実装時に閉じる範囲と証拠 |
|---|---|---|
| G5/P17：RZ場を参照するXYZ粒子 | 静的no-swirl・点接触profileを実装。連続帯電・三成分OU・確率壁、source生成と結果利用を公開経路へ接続し、独立数学検証・公開配布を確認 | 下記の完成条件と[実装記録](solver/evidence/rz_xyz_2026_11_26/README.md)で、A/Pの時間/path/ensemble感度、品質・性能・配布の実行範囲と未認定事項を確認する |
| G5/P17：直接3D geometry/field | 全体の採用対象。現行geometryは2D volume/line2で直接3D reader・計算は未実装。RZ回転とは別経路 | tet4/tri3・P1tetを最初に閉じ、regular3Dを別subgateで追加。直接読込み→source→同じengine→結果利用、空間/時間・面hit・容量を独立確認 |
| G3：非線形gas interaction輸送 | 有限速度の平均dragとcollision quadrature/jump/frozen oracleは実装済み。非線形noise/SDEを含む高drift確率輸送は未接続 | 抵抗と拡散tensorの仮定・保存則・漸近、実stage/state依存、壁後の確率path、対応積分。独立collision referenceと時間/path収束 |
| G3：粒子熱状態 | 背景温度fieldと既存drag/noise/熱泳動は実装済み。粒子温度の動的stateは未接続 | 熱収支・熱適応・drag/noiseとの温度authority、初期値、rate/bounds、運動との連成、保存/再開。熱的極限と独立reference |

3Dと時間変化の[設計参考](reviews/3d_transient_trajectory_extensions/README.md)は、2D定常を出発点とした差分説明です。
固定topologyの線形時間補間、実stageの場評価、連成charge、midpoint OU、durable出力/processは再実装対象に戻しません。
物理仮定・導出の採否は[technical research](technical_research.md)、採用済み式の適用域は[physics models](solver/docs/physics_models.md)が所有します。

## 空間・時間を共通基盤へ接続する工程

目的と全体の骨組みは[基盤設計記録](reviews/foundation_spacetime_design_2026-11-25.md)、現在のmodule所有はarchitecture、
fieldの数値契約は[空間・時間場設計](solver/docs/spacetime_field_design.md)にまとめます。
既存2Dの時間場を未実装へ戻さず、3Dを軸対称の一経路だけへ縮めません。
新module/selector/形式のstubは作らず、各段階を既存の一つのproduction経路へ接続してから公開します。

| 工程 | 実装で閉じる範囲 | 完了を判断する証拠 |
|---|---|---|
| C0：既存計算の責務分離・実装済み | preparation/dynamicsとfields/geometry packageへ実bodyを移し、MotionMap、layout identityとnode数、active-index構造検査のownerを整理 | [再構成記録](solver/evidence/restructure_existing_2026_11_25/README.md)の実行範囲・限界。既存2Dの独立oracleと科学payload、clock/RNG/accepted state、容量・public API。3Dの資格ではない |
| C1：自前の時系列入力・実装済み | 通常CSV mapping5のfield別snapshot列から、時刻・node/layout/hash・単位/basis・全時間coverageを既存linear-timeへ結線 | 同記録。自前CSV→canonical→create/check/run→result、非grid knotの解析軌道、範囲不足・ID不一致拒否とinstalled公開一巡 |
| C2：RZ場＋XYZの第一到達点 | 下記の静的RZ縦切りをsource・model・積分・回転面event・保存・clientまで閉じる | 非zero方位速度、軸通過、plane/cylinder/cone、残時間、結果だけのXYZ利用、資源とidentity |
| C3：直接native 3Dの静的縦切り | RZを経由せずtet4 geometry/tri3境界・同一P1tet field、XYZ sourceとtri面source encodingを読込み、同じengineへ結線 | affine3D field、三成分運動、triangleの解析hit・edge/corner、tet条件数/support、public一巡・checkpoint/worker・容量 |
| C4：regular3Dと時間場の組合せ | regular3Dの8node補間・supportを別確認。C2/C3のXYZ経路へ既存linear-timeを接続し、actual stage/hit/remainderを同時計で評価 | trilinear field、field別時刻列、入力時間幅と粒子dtの独立評価、時間変動中のhit・再開、明示した対応表 |
| C5：対象用途の3D物理 | 連続帯電、3D OU/Brownian、確率壁と必要forceをstage/bounds/適用域まで追加。下記の物理移行表を消費 | 解析極限、全共分散、角度law、3D path/ensemble、用途のpopulation。C2/C3の決定論的成功を代用しない |

順序の依存は、C0の共通facts、C1の入力/時計、C2/C3のXYZ状態・幾何、C4の組合せ、C5の必要物理です。
実装作業は固定した受渡しに沿って並行化できます。C2の全後続物理が終わるまで、C3の入力・要素開発を止める必要はありません。
C4/C5の組合せを使う時は、実際に選択したmodelとstatic/transientの範囲ごとに確認します。
直接3D geometry/fieldの読込みは採用工程であり、回転volume meshの生成をその前提にしません。
C3初回のphysicsはC2と共通の決定論的fixed charge/Coulomb、線形Epstein、重力・浮力、point contactと決定論的壁lawです。
E・u・gはXYZで明示し、RZ固有のno-swirl・軸方向g制限をnative XYZへ流用しません。RZ専用lift等と未接続の3D modelは拒否します。

周期延長・不連続・高次時間補間、異layout、時間窓storage、moving geometry等は下記の条件付きbacklogです。
この区別は将来の責務を決めるもので、3D/時間場の必要な仕事を「既存の線形補間があるから完了」とするものではありません。

## 静的軸対称RZ場＋XYZ粒子の完成計画

### ゴールと対象条件

今回の完成目標は、利用者が自分のRZ断面形状・静的背景場と粒子源を準備し、公開CLI/Pythonで機能選択、
入力作成、check/run/resumeを行い、元caseなしでXYZ軌道・壁到達・方位を含む分布とその時間変化を解釈・再利用できることです。
決定論的な第一到達点と、帯電・Brownian・確率壁を必要とする用途の実用完成を分けます。
以下は採用した完成条件です。静的XYZのsourceから結果利用までは実装され、公開計算と独立例を実行しています。
最終のA/P感度・品質・配布・独立レビューの進行と未確認は、上記の一つの実装記録へ束縛します。設計表だけで完成を認定しません。

形状とfield layoutはRZ、運動はXYZです。回転軸は既存のglobal z軸・既存原点とします。
最初に完成させるprofileは、選択するE・気体速度等のpolar vectorの方位成分を明示的に0とします。
気体のno-swirlは速度の条件であり、lift等で使う方位vorticityを0にする条件ではありません。各field roleの成分はmodel定義で決めます。
全3D mesh、任意軸frame、方位流、移動形状・二方向連成はこのprofileへ加えません。
粒子の方位速度や局在sourceは許し、粒子分布まで軸対称と仮定しません。
既存2D能力は同じengineで維持します。未対応model/contact/topologyを選んだ場合はprepareで理由を示し、成分dropや物理の暗黙変更をしません。

「定常」は背景のE/u/T等が時間不変という条件です。粒子の移動、release、捕集により粒子の占有分布は変化します。
静的場での時刻別occupancyと累積捕集は今回の結果利用に含め、背景場の時間補間を追加するR3まで先送りしません。
連続放出後の**定常粒子人口**を主張する場合は、物理rate/weight、流入・捕集・流出収支、過渡除外と観測窓の統計安定性を
別途確認します。静的fieldや最終frameだけではその主張は成立しません。

背景に方位流がある用途は、同じ静的軸対称でも別profileです。三成分円筒vector、軸上の方位成分、vorticity・force・boundsを
[数値設計](solver/docs/rz_xyz_design.md)に従って追加してから受理します。no-swirl完了を一般の軸対称vector対応とは表記しません。
直接3Dと時間依存場は基盤全体の採用目標として保持しますが、この静的RZ profileの完成条件には混ぜません。

### 再利用した基盤と変更した境界

C0/C1後の[現行architecture](architecture_proposal.md)を基点とします。共通prepare、stage/proof、RZ補間、通常時系列入力、
親時計、accepted commit、process、single writer、case不要のResultView/cohortは再実装しません。
既存確認は[再構成記録](solver/evidence/restructure_existing_2026_11_25/README.md)と
[撤去・確認記録](solver/evidence/retire_obsolete_2026_11_25/README.md)のsource範囲に限り再利用します。

| 変更の起点となった不足 | 現行で結線した責務と受渡し |
|---|---|
| `coordinates.resolve_motion_map`はXYとRZ meridionalだけ | RZ geometry/queryとXYZ motionを別factsとして解決。軸通過にmeridional foldを適用しない |
| `preparation`と`physics/catalog`がdata座標からmodel・field基底を同時に解決 | 入力field role/basisとmotion対応を同じcatalog内で区別。必要場が存在してもRZ専用modelをXYZへ受理しない |
| `dynamics`、`physics/runtime/compiled`のvector packは幅2 | RZ入力packからXYZ stage packへのoffset・幅・変換をprepareで解決し、stageで一度だけ実行。式はXYZの実速度・Zを使う |
| `transport`のsupport queryとaxis foldが同じboolに依存 | 点/boxのRZ query写像をfoldから分離し、field support・局所proof・event候補が同じ座標ownerを使う |
| canonical/source builderがgeometry座標からsourceの幅・意味を決める | sourceの位置encodingと速度基底を明示。internal XYZ、surface facet/parameter/thetaをpublisherとprepareまで結線 |
| `cpu/integrators/stochastic`のstate、dense、enclosure、scratchが幅2 | 同じstate宣言からallocation・検査・永続列を導出。method固有の三成分式と誤差・容量を確認 |
| `geometry/events/boundaries`は断面line2と二成分path | RZ候補構造を再利用し、回転面primitive、実XYZ法線、最早hit、応答、残時間へ接続 |
| `output`がgeometryからmotionを推定し、frame/event/checkpointも幅2 | RZ geometryとXYZ stateを両方保持するcontext。final・frame・probe・event・checkpoint・readerを同時置換 |
| analysis/export/viewが先頭座標をrと扱う | XYZ一次記録からr/theta/sectorを導出。同じcohortで軌道・占有・捕集・面積を集計。列名、法線、単位と軸上未定義も更新 |

具体的なmodule配置は[基盤設計記録](reviews/foundation_spacetime_design_2026-11-25.md)、
RZ入力packとXYZ stage packの結線は[数値設計](solver/docs/rz_xyz_design.md)を正本とします。
独立した3D engine・runtime場sampler・CLI、汎用変換DAGは作りません。分布からのsource samplingはsource_builderのproducerが所有します。
選択できるが計算・保存できないselectorも先行公開しません。

### 実装の段階と完了条件

2D結果からの準備も対象に含めます。[3D入力準備設計](solver/docs/rz_xyz_preparation.md)に従い、
場の回転参照、分布からのsampling、既存rowの方位展開、保存pathの回転表示を別の利用経路として実装・確認します。
元に有効なRZ meshがあれば再利用し、必要な場合だけRZ再meshとfield転送を行います。
表示surfaceと条件付き3D volume meshの生成は下表の区別を持ち、mesh生成を省略して対象外とする説明にはしません。

| 入力・mesh・結果の利用経路 | 完成物と受入条件 | 完成させる段階 |
|---|---|---|
| 意味・RZ正規化と実現済みsource | SI/global zのRZ形状・場、XYZ internal rowまたはfacet/parameter/theta surface row。単位/basis/selection/side/IDが解決済み | R1。任意frame変換を既存CSV能力と説明しない。通常case出版へ接続 |
| 密度・放出則からsource生成 | 体積/面積加重sampling、方位と物性・速度・時刻のjoint law、独立な解析momentと生成再現性 | R2実用完成。source_builderの明示生成処理。R1の実現済みCSV読込みと区別 |
| 既存rowの方位展開 | 親子ID・weight・release epoch・方位/速度仮定を保持。輸送の新sourceとして出版 | R2実用完成。保存path表示とも、checkpoint再開とも区別 |
| RZ計算mesh | 既存geometry/layoutとsupportの対応、穴・axis・part。必要なremeshでは全依存fieldの転送/再生成とoff-node差 | R1は既存有効mesh再利用で完成可能。remeshは必要時の別producer。3D体積分割は不要 |
| 回転surface mesh | seam/axis/向き/開口、元facet/part対応、表示・交換の角度誤差budget | R1でXYZ view用を提供し、R2までに通常exportを閉じる。表示分割で計算hitを変えない |
| XYZ結果と分布 | case不要XYZ/RZ/sector export/view、時刻別占有と捕集、count/weight。surface密度は実面積を使用 | R1で軌道・event・時刻別count/weight、R2で面積/体積密度を含む用途の再利用まで閉じる |
| 保存軌道の回転表示 | 固定thetaのtrack、status/event/欠損、元weight・母集団保持 | R2実用完成。新3D solveと分離。表示本数を独立標本数へ加算しない |
| 条件付き3D volume mesh | 非縮退cell、共有面・seam・正Jacobian、体積、boundary/material ID、field/support転送とconsumer適合 | このprofileの完成条件外。外部出力または後続完全3D用。生成meshを未対応core用caseとして出版しない |

R0/R1/R2の静的profileは現行経路へ実装しています。R3は未実装です。
上記の実装状態と実行した確認は実装記録を参照します。各段階はselectorや配列幅だけの追加では完了とせず、
入力、実stage、event、保存、clientと独立oracleまで一つの縦切りで判断します。

| 段階 | 実装・確認する内容 | 次へ進むための証拠 |
|---|---|---|
| R0：既存基盤上で契約・referenceを固定 | C0/C1を再実装せず、既存記録と変更影響を照合。基底・幅、stage pack、対応model/method、誤差budget・代表規模を固定 | sourceと実入力identity、未対応組合せ、置換するreader/caller、独立解析例と観測前の受入条件。必要な既存2D確認だけを選ぶ |
| R1（C2）：第一到達点・静的決定論的XYZ | RZ→XYZ sampling、fixed charge/Coulomb、軸方向gravity、線形Epstein、exact/RK4/exponentialの対応範囲、point first hit、stick/escape/hold/specular/restitution。source、永続形式、結果client、processまで同時接続 | 自前入力の公開一巡、非zero方位速度の解析軌道、回転共変、軸通過、plane/cylinder/cone hit、残時間・同時hit、元caseなしの結果利用、出力/worker/resume identity、容量実測 |
| R2（C5のRZ用途）：対象用途の静的3D物理 | 連続帯電、対応する3成分joint OU/Brownian、確率stickと3D散乱、必要forceを下表の区別で追加 | 同じstageの運動・Z連成、OUの全共分散、立体角分布・保存則、確率path/ensemble収束、必要な全modelの結線。決定論的第一到達点のPASSを代用しない |
| R2の実用完成：準備・結果・配布まで閉じる | 上の利用経路表でR2とした生成・交換・密度集計を通常clientへ結線。R1で閉じた軌道・count/weightを再利用 | 自前入力からinstalled公開一巡、case移動後のexport/view、ID/weightと集計保存則、解析面積/体積、既存2D回帰・影響性能・README。source生成だけの成功で全経路を完了としない |
| R3（C4のRZ経路）：時間依存場との組合せ | 既存snapshot/補間/knot時計をXYZ経路へ接続し、stage・hit・残時間・resumeで同じ時刻を使用 | 静的極限、時間変動解析例、入力snapshot間隔と粒子dtの独立評価、連成係数の整合。周期延長・不連続・streamingは別条件 |

R2とR3の詳細順は必要な用途で決められます。今回のA/P由来のBrownian用途にはR2が必要であり、
R1だけで3Dの確率輸送・物理予測を認定しません。full-force式の対応と確率分布の比較は別に閉じます。
直近の静的軸対称目標にはR0→R1→R2を優先し、C3の直接3DやC4/R3の時間場の完了を待つ必要はありません。

実装の依存順は、**motion/source/pack → 三成分stage・path → 回転面hit/壁/残時間 → 永続化・公開一巡**です。
分布生成とresult consumerも同じsource・result契約へ接続しました。
R2のcharge・drag/追加force・OU・確率壁は個別oracleと公開連成例で確認し、用途の感度は別の実行記録へ残します。
工数や性能値は設計上の約束へ固定せず、実際の条件を持つ測定として扱います。

### 物理・壁・接触の拡張境界

下表は静的XYZで採用した責務と、追加modelへ要求する結線を示します。
選択可能なrevisionと適用域の正本は[physics models](solver/docs/physics_models.md)とcatalogです。
modelを一つ追加する場合も、式だけでなくfield role、stage、適用域・bounds、dense/event、保存説明と独立検証まで対応させます。

| 区分 | 静的XYZで採用した内容・境界 | model追加でも保持する確認 |
|---|---|---|
| 電気力・重力 | 同stageのZとno-swirl E、明示した軸方向g。浮力は排除体積・gas densityを独立入力として保持 | Eの局所基底とCartesian加速度。一定radial成分は一般にCartesian定数ではない |
| drag | 対応する線形dragをXYZ相対速度へ結線。未対応則は適用域・proofを閉じて追加する | scalar緩和率、方位速度の減衰、全選択作用を含むspecialization証明 |
| charge | fixedと対応continuousを同じstate・engineで扱う | 同stageのx/v/Z、rate/Jacobian、finite invariant、hit/denseのZ。charge専用subcycleを作らない |
| Brownian | FDT/prescribedを別revisionで三成分化。noiseの意味をdragから黙って変更しない | joint位置・速度増分と全共分散、条件付きsplit、path/bound、hit後fresh root。2Dのradial分布を3Dの正解にしない |
| 熱泳動・DEP | scalar primitive/gradient authorityを保持してXYZ stageへ結線 | scalar勾配の基底変換、電気半径・grad(E²)、stage/proof。vector成分勾配の単純な回転とは分ける |
| ion drag | literal prescribed多項式を同stage Zへ結線。未対応kinetic revisionは拒否 | vector係数とZ、イオン相対速度、no-swirlの前提・適用域 |
| lift | 明示したXYZ rotation revisionを採用。2D専用式を自動承継しない | vorticity・相対速度からの式と符号・適用域。未対応を拒否する |
| 壁 | 決定論的law、確率stick、立体角一様の半球散乱を実装。planar/thermal lawを代用しない | 実法線・同時面、速さ/反発、角度分布。2D一様角、cosine diffuse、熱再放出は別law |
| 有限接触・periodic | point-only、periodicなし。既存2Dの機能は維持 | 拡張時は球と回転面/稜線/頂点、接触位置とcenter、軸を区別。XY periodicを暗黙拡張しない |

### 入口から結果までの受入

第一到達点でも次の利用経路を完了させます。通常APIの四操作、唯一のCLI、source producerとcoreの責務は変えません。

1. `models`相当の能力表示でXYZに対応するmodel・必要場・壁・拒否条件が分かる。
2. 自前RZ形状/場と最初のXYZ internal sourceを作成できる。surface位置はfacet ID・facet内parameter・実現済み方位角を正本とし、速度はXYZで保持する。
   R1では実現済みjoint rowを読み、coreがsurface位置を一度復元する。R2で加える面積samplingは入力clientが行い、coreはID/release/物性/weightを再samplingしない。
3. `check`がfieldとmotionの基底、XYZ sourceの初期containment/support、必要場とrun時間域、数値pathを成立させる前提、
   model/contact/topology、memoryをrunと同じprepareで確認する。実際のproposal全区間のsupportは、runtimeのstage・local enclosureで確認する。
4. `run`でfirst hit・残時間を含むXYZ状態を保存し、checkpoint/resumeとworker数変更で科学的な意味を維持する。
5. `inspect/analyze/export/view`が結果contextだけでmotionを判別する。XYZを一次記録とし、RZ射影、方位量、XYZ表示・平面投影を区別する。
   `x`を半径と誤読せず、軸上で定義できない方位量は未定義とする。計算粒子数/weight/物理濃度を混同しない。
   時刻別active占有と累積terminal捕集を区別し、表示範囲とsource weightの意味を保存する。R2の密度集計はwaferのannulus/sector面積も明示する。
6. 既存2D例題とcheckout外のinstalled-wheel利用を確認し、XYZの自前入力一巡を既存release workflowへ加える。

入力/結果/checkpointの新しい版番号は、それぞれのownerが実装時に変更内容から決めます。
古いP17案の番号を流用せず、geometry RZ2・state XYZ3・field component/basisの独立性を同じ形式で表します。
置換する形式のreaderやaliasはcoreへ残さず、保持すべきnative観測・独立oracle・過去実行物自体は削除しません。

### 完成判断と未確認の扱い

数理・幾何の正しさ、用途に対する精度、利用可能性、容量・速度を別々に判断します。
解析解・保存則・回転共変・独立面hitを先に使い、粒子dt、入力mesh/転送、event局在、Brownian path/ensembleを別軸で評価します。
誤差budget、対象母集団・時刻・観測量、失敗の扱いは実行前に登録し、結果に合わせて許容を拡大しません。
3D stochastic結果は分布・到達先/時間・不確かさで評価し、nativeとの同一乱数pathは要求しません。

R1完了では、非零方位速度・軸通過・反射後残時間を持つ解析例と、自前RZ入力からcase不要consumerまでの一巡を必須にします。
R2の実用完成では、選んだ用途のforce/charge/wallに未対応項目がなく、入力生成・全区間計算・時間別集計・配布例まで閉じることを必須にします。
A/P由来の今回の用途では、8 forceカテゴリと動的帯電の実装・適用域・結線を一つずつ確認します。
不適切な物理式をそのまま3Dへ昇格したり、未対応作用を外して完成としたりせず、採用revisionの根拠と未達を残します。

COMSOLは数理・幾何の小型oracleを実行する前提ではありません。用途の3D対応を比較で主張する場合には、同じ三自由度・入力・物理・壁のnative参照が必要です。
保存A/Pの`IncludeOutOfPlane=0`の二自由度結果や、その回転表示は3D referenceにはなりません。
3D native参照が確保できなければ独立解析検証と利用経路の完成を報告し、COMSOL対応だけを未評価として分けます。

設計上の受入条件と実行証拠は区別します。現行のXYZ独立例、A/Pの対応問題、時間/path/ensemble感度と
性能・配布の実施範囲は実装記録で確認し、進行中の確認を完了値へ補いません。
既存2DのPASSや計算時間を3Dへ付け替えず、sourceと入力・環境に束縛した記録を残します。

## 条件付きbacklog

| 項目 | 着手条件 | 必要な変更と完了証拠 |
|---|---|---|
| G1/G2：追加の外部入力・field表現 | 現行のselected nodal域、side、static/linear-time、layoutでは必要な入力を表せない | realized相関、物性、frame、identity、supportを保持。高次・不連続・多領域ごとの独立転送検証 |
| 周期・不連続・高次時間場 | 周期位相、切替、線形補間以上が用途に必要 | 入力時計・片側値・knot/phase・正値性と区間bound・resume。補間誤差と粒子dtを別に検証。moving mesh/feedbackは暗黙追加しない |
| 全snapshot常駐を超える時間場 | 実入力の全系列容量が常駐budgetを満たさない | canonical全体のhash/finite/制約/global extremaをbounded scanし、親barrierで検証済みwindowを共有。常駐と同じ補間・科学payload、pin/ACK/replay・再開と同時live容量 |
| 全材料・浮遊導体の独立電場 | gas-only縮約で対象問題を表せず、全材料のV/Q解が必要 | 材料epsilon、電源V/浮遊Q、界面、個別Q/global balance、gas側回復とcharge/ion/DEP依存再生成。独立材料/容量解とmesh評価 |
| surface charging・再飛散 | 表面stateや捕集後の再放出を用途が要求する | 壁の保存則、lifecycle、release authority、checkpoint。terminalを暗黙再活性化しない |
| G6：複数macroをまとめる同期 | 同一用途のprofileで毎macro IPCが支配的 | dt/knots/release/RNG、毎macro集計、観測、bounded ACK、accepted checkpoint/resumeを維持。途中死、科学identity、時間/memoryを比較 |
| NUMA・GPU・out-of-core | 実host、粒子/場規模、accuracy/SLAが必要性を示す | 単一経路と同じmodel/RNG/event/result意味。転送・serializationを含む容量、end-to-end費用、独立正しさ確認 |

必要性が未確定な設定名、stub、別engine、自動tuner、互換aliasを先行追加しません。
既存の独立collision oracle、解析解、native観測を、productionへ接続されていないことだけを理由に削除しません。

## 実装不足と区別する評価上の残件

- **用途精度**：deterministic、field/time、event、Brownian path、reference精度を別々に確認します。
  nominal dtや全区間件数だけで選択window・accepted pathの収束を認定しません。controller追加は必要性と費用を測定して決めます。
- **native parity**：同じ問題・入力・観測意味と独立resolution/ensembleが必要です。保存A/Pの実用的対応を全方程式の数値資格へ広げません。
- **装置予測**：物理的なsource rate/weight、capture/reemission則、実験比較が必要です。計算粒子数や数値stickだけでは付着fluxを認定しません。

これらは全機能の利用を止める一括gateではありません。要求する用途と観測量を選び、不足する証拠を明示します。

## 現行実装と過去工程の追跡

0.5.0の全領域改良・実行・独立レビューは[foundation記録](solver/evidence/foundation_2026_11_23/README.md)が所有します。
[初期撤去](solver/evidence/retirement_2026_11_23/README.md)、[意味・境界の再編](solver/evidence/resolved_semantics_2026_11_23/README.md)、
[追加撤去](solver/evidence/current_only_2026_11_23/README.md)は各source段階の履歴です。
過去P00〜P22/G1〜G4/0.1〜0.3工程を現在の未実装一覧へ戻さず、修正済み指摘と有効な残件を区別します。
