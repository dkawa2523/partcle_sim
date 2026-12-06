# 空間場と離散時刻場を粒子軌道へ接続する設計

本書は、既存2Dと、軸対称RZ場を使うXYZ運動、直接3Dデータを使うXYZ運動に対し、
場の空間表現・時間表現・保存方法を独立させる採用設計です。**新しい3D入力・計算・時間窓読込みは未実装**です。
通常CSV系列入力と固定topologyの2D線形時間場は既に実装されており、それを未実装として作り直す計画ではありません。
現在の能力・式は[製品仕様](../../product_specification.md)と[numerics](numerics.md)、
将来の責務・directory案は[基盤設計記録](../../reviews/foundation_spacetime_design_2026-11-25.md)、工程は[実装計画](../../implementation_plan.md)が所有します。
RZ回転面とXYZ数値pathは[3D数値設計](rz_xyz_design.md)、軸対称sourceと回転meshは[入力準備設計](rz_xyz_preparation.md)を参照します。

## 1. 「時間変化する分布」の役割を先に決める

| 入力の意味 | 軌道計算との接続 | その入力だけでは決まらないこと |
|---|---|---|
| 電場・流速・温度・背景粒子密度等のfield snapshot | 実stage位置・時刻で時空間補間し、選択したforce/rateへ渡す | 元計算で保存されなかった高速変動、別モデルの物理適用域 |
| 粒子源の空間・時間発生rateや放出flux | 入力producerが明示した測度でjointな位置・時刻・物性をrealizeする | 速度・電荷・mass等をrateだけから推定すること |
| 粒子の濃度・占有分布のsnapshot | 保存結果の集計、または条件を宣言した新source生成に使う | 同一粒子の対応、速度、個別軌道、壁interaction、RNGの履歴 |
| 同じIDを持つ粒子trajectory snapshot | 結果consumerが欠損・event・clockを保って表示・比較する | 点間の未観測反射や一般の3D方位運動の復元 |

したがって、濃度分布を時間補間しただけで、その分布を作った各粒子の軌道が復元できるとはしません。
背景場を補間して新たな軌道を解く処理と、保存粒子の分布を補間表示する処理は別です。
新sourceへ変換する場合の測度・weight・新release epochは入力準備設計に従います。

## 2. 現行コードから引き継ぐものと変更が必要な結合

以下はコードの読取りで確認した事実です。本書作成時に新しい数値計算・test実行を行ったという意味ではありません。

| 現行の根拠 | 既にある能力／拡張時の注意 |
|---|---|
| [case_format.FieldDataと検査](../src/chamber_particles/case_format.py) | staticは`values[N,C]`、時間場は狭義単調な`time_s[T]`と`values[T,N,C]`。各fieldが自分の時刻列を持つ。geometry/layoutは2Dだけ |
| [fields.PreparedFieldSet](../src/chamber_particles/fields/runtime.py) | required fieldは一つの共通layoutへ束縛。required物理場はnodal、layout全cellがsupportedであることを要求する |
| [fieldsのstage sampling](../src/chamber_particles/fields/runtime.py) | stage位置で得た同じcell/weightを二snapshotへ使い、stage時刻で線形合成。範囲外はholdせず失敗する |
| [time_grid.MacroGrid](../src/chamber_particles/time_grid.py)と[preparation.prepare_run](../src/chamber_particles/preparation.py) | required fieldの全knotを固定macro gridへ併合。観測や個別releaseで全粒子stepを切らない |
| [dynamicsのstage合成と局所範囲](../src/chamber_particles/dynamics.py) | 実stageの位置・時刻・速度・Zを同じfield/physics合成へ渡す。局所certificateは位置boxだけでなく時間区間も渡す |
| [fieldsの局所snapshot範囲](../src/chamber_particles/fields/intervals.py) | 対象時間区間を挟むsnapshotだけを使って局所primitive rangeを包絡。point評価の成功と区間support証明は別 |
| [fieldsのspatial_gradient](../src/chamber_particles/fields/runtime.py) | 現在のgradient入口はstatic nodal fieldだけ。時間場samplingの存在を、時間依存gradientや全派生量のstage生成能力へ広げない |
| [canonical reader](../src/chamber_particles/case_format.py) | NumPy値配列を一括取得する。全snapshot常駐を、HDF5に保存しただけで逐次読込み済みとは呼ばない |

C0では`NumericFieldContext.layout_kind`と`local_node_count`を分離し、samplingと局所rangeの両方へ渡しました。
四nodeのtet4を、既存四node Q1 quadと同じtagへ追加してはいけません。query次元と3D要素kernelの追加は後続工程です。
この変更は任意次元・任意要素のplugin化を目的にしません。

## 3. 五つの独立した事実を保持する

| 事実 | 表すもの | 他の事実から推論しないこと |
|---|---|---|
| geometry | 粒子の物理領域、材料面、開口、part/material/boundary | fieldのmesh、時間snapshot、表示surface |
| field layout | sampleする座標、cell/basis、association、support | 粒子stateの次元、全physicsでの対応能力 |
| stored value basis | scalar、RZ vector、Cartesian XYZ vector等 | geometry名だけによる成分drop・zero padding |
| motion/state | XY、RZ meridional、XYZの位置・速度・Z | field queryの次元、sourceのsampling則 |
| field time/storage | staticか時間列か、補間policy、全体identity、値を保持する方法 | macro dt、観測時刻、粒子release、移動形状 |

許可する組合せはprepareで一度解決します。初期の採用経路は次の閉じた組合せです。

| 経路 | geometry / field query | motion | 時間の扱い |
|---|---|---|---|
| 現行XY / RZ meridional | 対応する2D座標・既存layout | 2成分 | static / 固定topology線形snapshotを維持 |
| RZ場＋XYZ | RZ / 2成分query | XYZ / 3成分 | staticを先に閉じ、既存時間補間との組合せを次に確認 |
| native 3D P1 | 静的tet4 / 同じtet4 layoutのXYZ query | XYZ / 3成分 | staticを先に閉じ、同じ固定topologyの時間場へ接続 |
| native 3D regular | 静的3D geometry / 全域を覆うregular3D box | XYZ / 3成分 | P1とは別のsupport確認を閉じてstatic/timeへ接続 |

native 3Dの初回subgateは、tet4 geometryと同じP1tet field layoutの対応です。
regular3Dとtet4 geometryの組合せは、convexなfield support boxによるdomain包含等を別に確認して追加します。
RZ geometryにCartesian3D fieldを重ねる等の混成経路や、fieldごとに異なる空間layoutを持つ経路を、この表の直積として自動受理しません。
複数layoutが必要になった場合はlocator/owner/supportと容量を追加設計し、現行の一回locateを無根拠に維持したとは扱いません。

## 4. 空間補間と時間補間の接続

### 4.1 実stageで一つのfieldを評価する

fixed layoutの空間補間を \(S_\xi\)、field固有の時刻列を \(t_{f,k}\) とします。
stageの実位置・実時刻 \((X_s,t_s)\) について、必要なら座標ownerがquery位置 \(\xi_s\) を作り、

\[
\alpha={t_s-t_{f,k}\over t_{f,k+1}-t_{f,k}},\qquad
\widehat F_f(\xi_s,t_s)
=(1-\alpha)S_{\xi_s}(F_{f,k})+\alpha S_{\xi_s}(F_{f,k+1})
\]

を評価します。RZ vectorなら、このsample済み値を同じ実stage位置のCartesian基底へ変換します。
先にsnapshotを3Dへ複製する必要はありません。Cartesian vectorなら、その明示された基底でphysicsへ渡します。

空間のowner/cell/weightはstage位置で一度決め、二snapshotへ同じ値を使います。
fieldごとに時刻列が異なっても、空間layoutが共通なら空間探索は共有でき、時間bracketは各fieldが持ちます。
全fieldを巨大な共通時刻列へ再samplingする処理は必須にしません。

static fieldは同じ評価経路の一snapshot表現です。時間補間のために粒子stateやfield selectorを複製しません。
static/dynamicの選択、field値、support、numerical statusを別に保持します。
試行用の有限値が得られても、support外proposalをeventなしで受理しません。

### 4.2 native 3Dのdomainと空間basis

初回native 3Dは、選択された静的volumeをconformingなtet4で表す入力だけを受理します。
全cellは有限な座標と相異なる四頂点を持つ非退化tetで、符号付きJacobianの向きと条件数を確認します。
cell内部の重複を認めず、隣接cellの交わりは共有するface・edge・vertexと一致させます。
正Jacobianだけでは、volumeの重複や未説明の隙間、境界の完全性を保証したとは扱いません。

face incidenceは内部faceが二cell、外面faceが一cellとし、内部では両cellの外向きnormalが反対になることを確認します。
外面のoriented tri3は各外面faceへ一度だけ対応し、boundary/partと外向きnormalを保持します。
外面を漏れなく割り当て、穴の内面や分離したdomainも含め、選択volumeの閉じた境界として解決します。
outlet/escapeもこの計算domainの境界facetであり、未割当てのsurface穴を許す指定ではありません。
内部mesh faceを材料wallと推測せず、solidを除外したvolumeの外面として表せないembedded wall、
surface-only入力、非conforming接続・非manifold・重複cellは初回経路では拒否します。
任意surfaceの修復やvolume meshingをprepareのfallbackへ持ち込みません。

P1tet4は、この有効なtetのbarycentric weight四つを使う線形補間です。
初回はgeometryと同じnode/connectivityをfield layoutへ束縛し、共有face上のownerと境界での丸めを確認します。
regular3Dは各軸の二つのlinear weightの積による八node trilinear補間です。
axisごとの位置・index・spacingと平坦化順を形式に束縛し、配列のshapeからXYZ成分順を推測しません。

これらの内部では非負なpartition-of-unity weightが得られるため、nodal extremaからの保守的な値boundを構成できます。
float64でのweight・積和の丸めとgeometry scaleは、その要素の演算数・conditioningから評価します。
既存2Dの四node用roundoff budgetを八node3Dへ無修正で適用しません。

curvilinear hex、一般prism、高次要素、discontinuous field、cell-associated物理場は別の対応です。
canonicalに値が格納できることと、選択physicsのstage・適用域・区間証明がその表現を扱えることを区別します。
STL等のsurfaceだけから、volume fieldのcell・内部値・supportを推定しません。

### 4.3 全区間のsupportと値bound

stageのpoint値だけでは、数値path全体の安全性を証明できません。
integrator/eventが要求する \(X([t_a,t_b])\) の包絡と時間区間を受け、関連するspatial cellと、
\([t_a,t_b]\) を挟む全snapshotを含むrangeを作ります。
RZ場＋XYZでは、XYZ boxを保守的なradial/axial boxへ写す規則も3D数値設計に従います。

線形時間補間の凸性と空間weightの凸性を使い、候補node/snapshot extremaへ丸め幅を加えます。
「midpointで小さい場だった」「両端の値が適用域内だった」だけでforce/rateの全区間boundを縮めません。
局所candidate容量を超えた場合は区間を細分化し、range unavailableをzero contributionとしません。
値boundが得られたことと、そのbox全体がfield support内にあることも別の証明です。

## 5. 離散時刻、粒子step、event、観測を混同しない

### 5.1 線形snapshotを基本policyとして引き継ぐ

field時刻は有限かつ狭義単調増加、時間場は少なくとも二snapshotを持ち、値shapeは対応する`[T,N,C]`です。
端点は閉区間として受理し、時刻範囲外は外挿・hold・clampしません。
required fieldはprepareでrun全時間域を覆うことを確認し、実行中の範囲外stageはfield failureにします。
geometry・layout・association・basis・supportが同じ時刻系列だけを一つのfixed-topology fieldとします。

全required fieldの内点knotを、既存の固定macro gridへ併合します。
このownerは`time_grid.MacroGrid`のままです。field-specificな時刻探索から第二schedulerを作りません。
fieldの傾きが変わるknotをmacroが跨がないようにし、同じknotを重複境界にしません。
macro dtとsnapshot間隔は独立した解像度であり、knot併合が入力場の精度を認定するわけではありません。

RK4の各stage、指数midpointの実際の係数評価点、coupled charge、将来の3D OU rootも実stage時刻を消費します。
hit前の再評価・hit後残時間でも同じ時間場を使い、step始点のsnapshotを最後まで固定する別規則へ戻しません。
midpoint-frozen OUは選択methodの近似であり、変動係数SDE全体のexact解とはしません。

観測frame/probeはaccepted pathから読み、出力要求をproduction stepの境界にしません。
個別粒子のreleaseで全粒子macroを切らず、その粒子の最初の区間だけを短縮します。
新sourceの時計原点、field時計のoffset/phase、run時計の対応は入力側で解決し、表示時刻から推定しません。

### 5.2 不連続・周期・高次補間は別の採用判断

矩形パルスやON/OFFの不連続を、通常の二snapshot線形補間でならして同じ問題と扱いません。
後続対応では切替時刻、左右極限、時刻ちょうどの値、step終端stageと次step始端の片側評価、
壁hitが同時な場合の順序、resume identityまで定義します。時刻節点を置くだけでは片側値の問題は解決しません。
zero-order holdも明示的な数学modelであり、欠損時のfallbackにはしません。

周期延長には原点・周期・位相とseam条件が必要です。
連続周期なら端点値の整合、跳躍を含む周期なら左右極限とseamの順序を明示します。
時刻範囲不足を周期とみなしたり、負時刻を暗黙に剰余へ写したりしません。

cubic等の高次時間補間は、傾きの定義、正値性/単調性、overshoot、区間bound、knotでの連続性を独立に確認して採用します。
値が滑らかに見えることやsnapshot数が多いことだけを理由に初期方式へ加えません。
現行線形方式の数学的interpolantはpositive/nonnegativeなprimitiveの符号を凸性で保持します。
float64の丸めやunderflowで必要な値制約を満たせない場合は適用域・数値失敗として扱い、floorで補いません。
この符号の性質だけで元の高速変動を復元できるとはしません。

## 6. primitiveと非線形な派生量の時間意味

通常の物理modelでは、補間したprimitiveを同stageへ渡し、その状態からforce・charge rate・Jacobian等を計算します。
一般に、非線形な演算 \(H\) に対して

\[
H((1-\alpha)F_0+\alpha F_1)\ne(1-\alpha)H(F_0)+\alpha H(F_1)
\]

です。例えば \(E_1=-E_0\) なら、midpointの補間Eは0ですが、snapshotの \(|E|^2\) を補間した値は通常0ではありません。
\(\nabla|E|^2\)、plasma closureからの密度、電子収集rate、Z依存ion係数等でも、この違いを隠しません。

採用する入力は次のどちらかを明示します。

1. **stageの物理演算**：入力primitiveを補間し、選択modelが同stageで派生量を計算する。
   必要な空間gradient・係数・bounds・適用域までそのmodelが対応していることを要する。
   時間場との初回公開範囲は、このstageから区間証明まで接続されたmodelだけとします。
   必須の派生量やgradientが未対応ならprepareで理由を示して拒否し、保存係数の補間へ自動的に切り替えません。
2. **独立したprescribed場**：保存した派生係数自体を、その宣言した空間・時間補間で評価する数学reference。
   元primitiveとの節点/snapshot一致と、knot間での演算同値性は別であり、同じ物理式をexactに評価したとは扱わない。
   この経路は利用者が明示して選ぶmodelであり、通常modelの不足を隠す互換経路にはしません。

現在のstatic nodal gradient APIを使えることは、時間依存Eのgradientや \(\nabla|E|^2\) をactual stageで生成できる証拠ではありません。
固定の線形空間作用素なら時間補間と微分を交換できる場合がありますが、basis・recovery・supportと演算順を確認します。
Eから二乗・gradientを合成する非線形chainや、保存Vと独立に回復したnodal Eへ、その交換を一括適用しません。

既存の[field_generation](../src/chamber_particles_tools/field_generation.py)は、宣言した依存field・layout・clock・物性と全outputのfreshnessを検査します。
hashの一致はknot間の数学的同値性を証明せず、producer自身が依存量をruntimeで再生成することもありません。
未宣言の独立prescribed fieldは合法な入力として保持し、field名から依存を推測する一般DAGや自動再計算を追加しません。
同時に、変更したEへ旧plasma/ion/DEP係数を残して、同じ生成modelから得た整合caseと称することも拒否します。

## 7. 入力meshの時間変化と値の時間変化を分ける

初期対象は静止geometry・固定layoutです。外部計算でsnapshotごとにremeshされた場合、そのまま`values[T,N,C]`へ積みません。
入力producerが同じ物理frame/side上の共通target layoutへ各snapshotを転送し、ID対応、support、補間・保存量の誤差を確認して出版します。
元のnode番号が偶然同じであることや、node数が等しいことを同じlayoutの証拠にしません。

その転送が必要な場合も、元snapshotの時間解像度、空間transfer誤差、粒子dtの誤差は別です。
正値scalarの転送、保存が必要な密度・fluxの積分、界面side、vector/tensor基底、依存係数の再生成を明示します。
consumerが数密度を読むことと、field producerが質量等を保存することを混同しません。

物理的に壁が移動するmoving geometry、時間でdomain/support自体が変わる問題、粒子から背景場へのfeedbackは別のworkstreamです。
固定meshへの数値転送でこれらの物理的変化を消して同じ問題と呼びません。
移動形状を扱うには時空間境界、wall velocity、接触・残時間、sourceとresumeの追加契約が必要です。

## 8. 全snapshot常駐と将来の時間窓読込み

現行の全snapshot常駐を初期実装でも維持します。staticとtime場のschema・logical identityは同じfactを表し、
値の保持方法だけを変える場合に物理補間policyを変更しません。
memoryには全field snapshot、空間index、共有input、stage/range workspace、転送時の同時live容量を含めます。

全常駐が用途の容量を満たさないと実測された時に、時間窓方式を別の具体的変更として導入します。
通常linear場では一つのbracketに二snapshotが必要ですが、単に二枚読めば完成ではありません。

- 初期のcanonical検査・logical hash・finite/value constraint・global extremaは全時系列に及びます。
  将来はbounded scanで同じ事実を得る必要があり、未読部分の検査を省略してprepare成功としません。
- field runtimeはrequiredなspanとbracketを解決し、canonical読込境界が検証済みbytesを取得します。
  将来の具体的なI/O分離先は`field_storage.py`とし、canonical ownerの下でread-only frame/chunkの取得・検証を担当します。
  これは未実装の資源境界であり、空のmoduleや第二readerを先行追加する指示ではありません。
  compiled stageにHDF5 handleやPython callbackを持ち込みません。
- 親のmacro barrierで、workerと出力replayが旧windowを消費し終えたことを確認してから共有viewを交換します。
  壁後の残時間、dense読取り、同期ACK中の配列を上書きしません。
- local range/proofが必要とするsnapshot全体をpinします。二枚という固定仮定はlinear・単一bracketの成立条件付きです。
- 全系列identityとsnapshot/window identityを結び、再取得するwindowを同じ入力と確認します。
  file pathや現在windowのhashだけでは、未読/再読区間の同一性を証明しません。
- checkpointは数値状態・時計・入力identityを保持し、cache cursorだけを再開のauthorityにしません。
  resume時に正しいwindowを再構成し、常駐方式と同じ科学payloadを確認します。

これは既存の親時計・process ownerへ接続する資源変更であり、第二scheduler、全量prefetch framework、
worker側writerや粒子ごとのI/Oを導入する理由にはしません。

## 9. 実装前に閉じる受渡しと独立確認

概念上の受渡しは、準備済みfieldの空間basis/support、field固有の時刻列とpolicy、immutableな値span、
query位置・stage時刻、sample結果とstatus、位置/時間区間のrangeです。
これらを固定numeric recordで結線し、文字列metadataやmodel名をhot loopで再解釈しません。
予定する`fields/temporal.py`はbracket/weight/時間区間範囲を所有し、物理式・親時計・値のI/Oを所有しません。
空間要素とruntimeの具体的directory案は[基盤設計記録](../../reviews/foundation_spacetime_design_2026-11-25.md)へ一度定義し、
旧`fields.py`等のaliasを残す設計にはしません。

| 検証対象 | 独立referenceと区別する誤差 |
|---|---|
| static/time退化 | 全snapshot同値の数学的static極限を丸め・method budgetで照合。演算経路の異なる結果のbitwise一致や容器bytesの一致を自動要求しない |
| 空間と時間の合成 | 解析的なaffine空間・linear時間scalar/vectorをregular2D/3D、P1tri/tetの独立値へ照合 |
| temporal stage | 一様 \(E(t)=E_0+a t\)、fixed q/m、dragなしの \(v=v_0+(q/m)(E_0t+a t^2/2)\)、\(x=x_0+v_0t+(q/m)(E_0t^2/2+a t^3/6)\) |
| 異なるfield時計 | 非grid knot・一致knot・run端点・field間で異なる時刻列。unionと各bracketを独立に照合 |
| eventと残時間 | 変動場の中のplane/cylinder/tri面hit、反射後再加速、同時knot、観測、resume |
| safety | 範囲外、欠損、basis不一致、time依存gradient未対応、未支持cell、有限point値だが区間support外を拒否 |
| 派生量 | Eと−Eのsnapshot、独立prescribedとprimitive-firstの差、古い依存field/clockを持つ生成群の拒否 |
| 資源方式 | 全常駐と将来windowのsample/accepted state/event、slab/workers/output/resume identityと同時live容量 |

滑らかなscalar場の固定位置で \(|\partial_t^2F|\le B\) なら、幅 \(\Delta t_F\) の線形補間誤差は
\(B\Delta t_F^2/8\) で包絡できます。これはその滑らかさと時間微分boundを持つ入力の数学的極限であり、
不連続入力やsnapshot間で失われた振動へ適用しません。
粒子dtを細かくしても、粗い入力snapshotの欠落情報は復元できません。
時間snapshot間隔、空間mesh/transfer、粒子dt、event局在、将来の確率path/ensembleを別々に変えて評価します。

既存の[time-field公開scenario](../tests/scenarios/test_time_dependent_field_run.py)、
[field interpolation検証](../tests/verification/test_fields.py)、[macro grid検証](../tests/verification/test_time_grid.py)は再利用・拡張の起点です。
本書はそれらの過去PASSを3Dへ移すものではなく、新しいtest・source・実行済み証拠を作ったとも主張しません。
実装後の採用式・数値規則・形式は各現行ownerへ統合し、本書を未完の設計と採否理由へ整理します。
