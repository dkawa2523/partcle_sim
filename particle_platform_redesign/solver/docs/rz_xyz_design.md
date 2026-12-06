# 静的RZ場を使うXYZ粒子軌道：設計と拡張境界

## 目的と、この文書の役割

静止した軸対称形状と静的なRZ背景場を再利用し、粒子の位置・速度をCartesian XYZで解く一方向連成を扱います。
軸対称なのは形状と場であり、粒子源の方位角、速度、個々の軌道や有限粒子で観測する分布に軸対称性を強制しません。
回転体をvoxelや三角形surface meshへ置き換えることも計算の前提にしません。

現行には`axisymmetric_rz_xyz`の状態・場の変換、回転面のpoint hit、三成分stage、対応する連続帯電・追加force、
joint OUと半球散乱、入力から結果再利用までの経路があります。実装したこと、独立oracleで検査した性質、
実際のA/P用途で確認した範囲は別です。実行済み・未確認・修正中の項目は[現在の実装記録](../evidence/rz_xyz_2026_11_26/README.md)に固定します。
本書はその実行receiptや数値仕様を複製せず、採用した構成の理由と後続拡張の境界を説明します。

| 理解・判断すること | 正本 |
|---|---|
| 利用できるprofile、失敗時の確認先 | [support guide](support_and_errors.md) |
| 入力の状態基底、source、geometry/fieldの形式 | [case format](case_format.md) |
| 式、係数authority、適用域、motion別model | [physics models](physics_models.md) |
| stage、数値path、support、first hit、RNG、accepted prefix | [numerics](numerics.md) |
| 保存state、context、event、再開と結果利用 | [result format](result_format.md) |
| RZ結果からの入力準備、源の測度、表示・交換mesh | [軸対称入力準備](rz_xyz_preparation.md) |
| moduleの責務、将来の直接3D/時間拡張の構成 | [architecture](../../architecture_proposal.md)、[空間・時間場設計](spacetime_field_design.md) |

現在のXYZ profileは静的なselected required fields、no-swirlのRZ vector、point contact、周期topologyなしです。
sourceのcontact radiusは厳密に0、material ruleは`particle_center`を要求し、正のcontact radiusをprepareで拒否します。
完全3D mesh、非軸対称場、swirl、移動形状、粒子から場へのfeedback、finite-radius contact、時間依存XYZは後続拡張です。
既存2Dの時間補間・finite contact・XY translation periodicの実装を、そのままXYZの対応証拠にはしません。

## 1. 場、形状、運動を別々に扱う理由

RZ背景の一点は\((r,z)\)、粒子のstateは\(\boldsymbol X=(x,y,z)\)、\(\boldsymbol V=(v_x,v_y,v_z)\)、電荷数\(Z\)です。
geometry/layoutが二列でもstateは三列であり、表現幅をgeometryから推論しません。固定電荷は同じstateの\(\dot Z=0\)です。
ID、release時刻、lifecycle、event ordinal、hintは物理stateと別に保持します。mass、drag径、電気半径、排除体積、接触半径、
model weightも独立したauthorityを持ち、一つの径から実行中に再生成しません。

source tableは実現済みXYZ位置・速度を保持します。surface sourceの位置authorityはRZ facet、facet内parameter、実現済み方位角です。
coreはそこから一度だけXYZ位置を復元し、独立したXYZ位置を重ねて二つの位置authorityを作りません。
速度は三成分で保持します。角度・空間分布・物理weightの選択は[入力準備](rz_xyz_preparation.md)に従い、coreは再標本化しません。

実stage位置から\(r=\operatorname{hypot}(x,y)\)を求め、既存samplerでscalarとRZ vectorを評価します。
\(r>0\)でno-swirl vectorを

\[
\boldsymbol A_{XYZ}=A_r(x/r,y/r,0)+A_z(0,0,1)
\]

へ写します。scalar gradientも、入力が\((\partial_r s,\partial_z s)\)なら同じvector変換です。
DEP等の生成依存は元のfield producerの記録に従い、座標変換だけを理由に独立prescribed係数を再生成しません。
保存されたRZ成分の偏微分はCartesian Jacobianと同一ではなく、基底の空間変化を必要とする証明は別に導出します。

| 所有者 | 確定する事実・処理 |
|---|---|
| catalogとprepare | field role、単位・格納basis、modelのmotion対応、数値profile |
| fields | RZでのlocate、補間、support、同一点のowner |
| coordinates | XYZ点/boxのRZ像と、RZ vectorのXYZ基底変換 |
| dynamicsとphysics runtime | input packとstage packのoffset/幅を解決し、実stageで一度だけ変換 |
| physics compiled | 同じXYZ速度・位置・Zでforce、rate、適用域とboundを評価 |
| integrators | 三成分の数値pathと、その位置・速度・chargeの評価・enclosure |
| geometry/events | RZ候補から実回転面の最早hitとincident集合を局在 |
| boundaries/transport | 一回の物理応答、accepted commit、残時間とlifecycle |

これにより別の3D sampler、COMSOL専用engine、各forceに複製した回転式を増やしません。
input vectorは二成分、stage vectorは三成分になり得るため、両packのindexが同じとは仮定しません。

### 軸とno-swirl

\(x=y=0\)は材料面がなければeventではありません。XYZではsigned radial chartもaxis foldも使わず、速度を連続に進めます。
軸上で方位基底は未定義なので、入力が軸上radial値0を保証するvectorだけを\((0,0,A_z)\)へ写します。
任意の方位角やepsilon半径で埋めず、近軸の非零値をclampしません。軸値0だけで任意の高次滑らかさを証明したとは扱いません。

no-swirlは背景速度の方位成分0を意味し、粒子の\(v_\theta=0\)や方位vorticity=0を意味しません。
三成分の相対速度には\(v_\theta\)が入り、Cartesian方程式へ遠心力・Coriolis力を別forceとして重ねません。
角運動量は軸上でも\(L_z=m(xv_y-yv_x)\)から求められます。

## 2. 数値pathを変えずに三成分へ接続する

一つのengineが同じstageで運動とchargeを連成し、proposalを作り、earliest eventと全prefixのsupport/適用域を確認してからcommitします。
観測clockのためにproduction stepを切らず、frame/probeとhitは同じaccepted pathを読みます。

ballisticと証明されたCartesian一定加速度は解析pathです。RZで一定の非零radial電場はXYZ方向が方位で変わるため、
「全node値が同じ」だけではCartesian一定加速度へspecializeしません。
一般RK4のdense位置、速度extension、exponential midpointの短縮再積分はそれぞれのmethodの意味を保ちます。
特にRK4の物理的なvelocity extensionがdense位置polynomialの導関数であるとは仮定しません。

Brownianは凍結係数のjoint位置・速度OUを各Cartesian成分へ独立に適用します。
位置だけ後から方位展開する、または速度noiseだけを足して位置をEulerで進める方法ではありません。
FDTと外部指定のforce spectral densityは別の係数authorityで、後者をFDT温度へ黙って置き換えません。
条件付きtreeは親増分を保存し、leaf endpointから作るHermite pathをeventと観測が共有します。
その正確な制御点の包含はintegratorが所有し、event側がendpoint chordや別のpathへ再構成しません。

凍結係数の成分間cross covarianceは0ですが、state-dependent係数を持つ全軌道の成分独立性は主張しません。
横方向平均0、分散\(\sigma^2\)の独立Gaussian位置成分なら
\(P(R\le a)=1-\exp[-a^2/(2\sigma^2)]\)です。これは2D signed-radialの絶対値分布と異なる独立oracleです。
有限depth Hermite pathのfirst hitを、連続OUのexact first-passageやzero-miss保証へ昇格しません。

式・安定算術・条件付きsplit・work規則は[numerics](numerics.md#inertial-brownian-integration)が所有します。
動的帯電、Talbot/DEP、prescribed charge polynomialとazimuthal lift等の式とXYZ対応範囲は[physics models](physics_models.md)で確認します。
未対応のkinetic ion-dragやplanar liftを、似た名前のXYZ modelへ自動置換しません。

## 3. 表示meshに依存しない回転面first hit

RZ facetを全周回転すると、水平線はdisk/annulus、鉛直線は有限円筒、斜線は有限円錐面になります。
RZ母線\((r_0,z_0)\to(r_1,z_1)\)、外向きunit normal\((n_r,n_z)\)の支持面は

\[
f(\boldsymbol X)=n_r(\operatorname{hypot}(x,y)-r_0)+n_z(z-z_0)=0
\]

です。支持面の根だけでなく、母線上の有限parameterも検査します。円錐式を二乗して得た候補を無条件に根としません。
axisの母線はmaterial wallへ変換しません。

### broad phaseと実pathの証明

XYZ boxの横方向最短距離と最長距離から、外向きに丸めたRZ boxを作り、既存BVHのfacet候補を得ます。
XYZ直線でも\(r(t)\)は通常非線形なので、両endpointをRZへ写したchordだけでは最小半径や壁越えを保持できません。
同じradial box写像をfield supportにも使いますが、material内外とfieldの有効域は別に検査します。
annulusの穴、masked cell、異なるlayoutを「壁hitなし」だけでsupportedにしません。

線形・二次pathは三次Bernsteinへ次数を上げ、RK4 denseとHermite leafはintegratorの補償済みcontrol boundsを使います。
locatorはimmutable root controlsを部分区間へ制限し、de Casteljauの外向き包含と左優先の探索で最早候補を局在します。
位置pathの導関数はroot controlsを先に微分してから制限し、深く細分した絶対位置の差による桁落ちを避けます。
この証明はendpointが両方insideでも途中でoutsideへ出るpathを検査できます。

非多項式の再積分exponential pathは三次polynomialへ置換しません。chordを使うには実position pathを含むtubeと、
そのposition pathの法線方向導関数の符号、有限facet範囲、位置・時刻budgetが必要です。
physical velocityやsecantのboundだけを導関数証明に流用しません。certificateが閉じない候補はrefineし、
work上限でも未解決なら明示failureです。一般のexponential壁到達の確認範囲は[実装記録](../evidence/rz_xyz_2026_11_26/README.md)で区別します。

### hit状態、法線、cornerと残時間

局在bracketの下端をaccepted prefixに選び、同じpathからx/v/Zを評価します。
場のsupportと適用域を保ったprefixに対して、位置budget内のcanonical wall projectionを行います。
single facetではRZ母線への射影、同時facetでは共通canonical nodeの意味を保ち、元の方位でXYZへ戻します。
これは面上の保存位置を確定する処理であり、内向きepsilon nudgeやfield supportの省略ではありません。

\(r>0\)の法線は\((n_rx/r,n_ry/r,n_z)\)です。axis上の水平diskには軸方向の法線がありますが、
円錐apex等の一意でない法線はfail-closedにします。同時incident集合とpriority/combined-normalは共通のcorner policyを使い、
応答後はpriorityで除外されたものを含む全incident面への内向き性を要求します。

active応答後はhit状態から残時間を進めます。accepted originのdeparture参照はmacroを跨いで保持し、
その起点で接する有限facetと実pathの厳密な内向き導関数を再確認した初期rootだけを除外します。
内部sourceにsource facet IDがない場合も、既知のaccepted interactionの寿命を失わせません。
未知のzero-time contact、別facet、後刻の再接触はこの参照で消しません。

bounded event arenaはRZ query幅2とXYZ位置・法線幅3を区別し、row/candidate容量を先に検査します。
回転面の証明stackは固定scratchとして再利用し、全粒子のpath treeや粒子別Python callbackは追加しません。
control boundsとworker私有scratchを含めて通常のmemory planへ算入します。詳細は
[numericsの回転面規則](numerics.md#revolved-point-contact-in-xyz)を正本とします。

## 4. 三次元の壁lawを別の物理意味として選ぶ

terminal、specular、restitutionは三成分stateへ作用します。specularは静止壁で速さを保存し、
restitutionは二つの接線方向へ同じ接線係数を使います。方位角を持たない2D法線をそのままXYZへ渡しません。

`isotropic_hemisphere`は速さを保存し、法線に対する極角と方位角の独立なdrawから方向を選びます。
方向の式・parameter・motion条件は[wall response laws](physics_models.md#wall-response-laws)を正本とします。
これは内向き立体角一様で、2Dの半円角度一様`isotropic`、cosine diffuse、thermal reemissionとは異なります。
入射速さを\(s\)、外向き法線を\(\boldsymbol n\)とすれば、平均は\(-s\boldsymbol n/2\)、法線と各直交接線成分の二乗平均は\(s^2/3\)です。
速さだけでなく、内向き性、これらのmomentと\(\mu\)のCDFが方向lawの独立基準になります。
立体角測度とcosine測度の導出は[PBRT第4版 A.5.2–A.5.3](https://www.pbr-book.org/4ed/Sampling_Algorithms/Sampling_Multidimensional_Functions)を参照できます。
これはsamplingの数学的参照であり、実際の装置壁の物理的妥当性を認定するものではありません。

確率stickは一回の物理hitで一回判定し、非stick branchに同motionのlawを指定します。
判定streamと二つの方向streamを分離し、出力頻度、配列順、worker数を乱数authorityにしません。
同じseedで方位回転した確率pathのbitwise一致は要求せず、回転共変は分布として検査します。
planar MaxwellはXYZへ流用しません。式と設定は[wall response laws](physics_models.md#wall-response-laws)が所有します。

## 5. 計算meshと派生meshを区別する

RZ geometry/field layoutは計算の正本です。回転surface triangleは表示・交換用の派生物で、元facet・boundary/partと方位区間を追跡します。
角度分割を変えても、元RZ入力から解くfield、hit、RNG、case identityは変えません。seamは同じ空間の接続であり、wall eventではありません。
軸上の縮退quadを残さずfan化し、面積0、winding、seam共有、元IDを確認します。

完全3D volume meshは別のproducerと、将来のcore対応を要します。生成する場合はRZ cellの回転、axis近傍の正Jacobian、
共有face/seam、part/material、boundary orientationを確認し、場を移すなら転送法、基底、supportと誤差を記録します。
2Dのtri3/quad4型へtetrahedron等の列を押し込まず、直接3D geometry/field reader、補間、support enclosure、surface eventを一緒に追加します。
このため、現在のXYZ軌道に3D volume mesh生成を必須依存として置きません。
具体的な分布・面積/体積測度・mesh生成の入力と出力は[入力準備設計](rz_xyz_preparation.md)が所有します。

## 6. 後続拡張で閉じる必要があるもの

時間依存RZ場では、既存snapshotの線形補間とrequired knotの時計、実stage時刻を再利用できます。
ただし現在XYZはstatic profileとして拒否するため、時間補間、XYZ stage/proof、再開と実observableを組み合わせて確認してから対応を追加します。
時間変化するprimitiveから生成したcharge/ion/DEP係数は同じ生成依存を保ち、古いE由来の係数との混合caseを作りません。
入力snapshot間隔と粒子dtは別の誤差軸です。粗いsnapshotで失った変動を粒子dtだけで回復できるとは扱いません。

swirlは\((A_r,A_\theta,A_z)\)という格納basisとstage変換、軸regularity、近軸boundを要します。
速度三成分の読取りだけでvorticity/liftの全式まで対応したとはしません。静的な単一値電位の電場と、一般prescribed vectorの能力も区別します。
非軸対称場ではRZ queryへの縮約を止め、直接3D samplerへ接続する必要があります。

finite-radius sphereと回転面の最短距離の一部はRZ母線へ縮約できますが、first contact、稜線/axis端点、最近点の非一意性、
contact normal、departureと残時間の証明はpoint hitとは別です。contact半径をevent paddingへ加えるだけでは対応しません。
sector計算には回転periodicのstate/vector基底・RNG・corner・resume契約が別に必要で、表示sectorから暗黙に選択しません。
moving geometryや粒子から場へのfeedbackは、さらに物理的な時間連成・状態・責務を定める別拡張です。

## 7. 独立referenceと結果の判断

2D退化の一致だけでは第3成分の喪失を検出できません。例えば
\(\boldsymbol X_0=(r_0,0,z_0)\)、\(\boldsymbol V_0=(0,w,0)\)、\(F=0\)なら

\[
\boldsymbol X(t)=(r_0,wt,z_0),\quad
r(t)=\sqrt{r_0^2+w^2t^2},\quad
t_{hit}=\sqrt{(R-r_0)(R+r_0)}/|w|
\]

です。\(R>r_0>0\)の円筒への到達、速度一定、\(L_z=mr_0w\)一定を独立に検査できます。
静止した軸対称回転面の鏡面hitも\(L_z\)を保存します。no-swirl線形dragなら\(\dot L_z=-\gamma L_z\)で、
一定gammaの解析極限は\(L_z(t)=L_z(0)e^{-\gamma t}\)です。
保存則は整合した解析入力で検査し、独立回復したnodal E/Vが厳密なgradient関係を持つとは仮定しません。

このほか、平面/円筒/円錐、二回横断、軸通過とdisk軸上hit、grazing/apex/corner、壁後残時間、同macro複数hit、
三成分force/G/J、OU full covariance、方向law、source測度、worker/出力/resume identityを組み合わせます。
各項目の確認能力と実行した範囲は[実装記録](../evidence/rz_xyz_2026_11_26/README.md)へたどり、
文書中の数式やtestの存在だけを実行済みの資格にしません。

誤差は背景場の抽出/補間とmesh、元RZ母線の形状近似、粒子dt、dense/event局在、Brownian path depth、
Monte Carlo標本数、reference自身の精度へ分けます。回転面を厳密に扱っても元CADの線分近似誤差は残ります。
全体RMSだけで狭いgapや重要停止先の差を隠しません。

確率輸送では同じ物理入力・source・分母・clockを揃え、停止先count、到達時刻CDF、active占有、速度/電荷分布、
方位分布をsampling uncertaintyと許容biasに分けて比較します。乱数pathの同ID位置RMSだけでも、最終総数だけでも合格にしません。
A/Pの保存二自由度解は3D referenceではなく、三自由度・source・model・wallを合わせたnative companionの実行証拠が必要です。
実用的対応、独立resolutionを伴う数値資格、実験による物理validationは[V&V方法論](../../vv_methodology.md)の別の結論として報告します。
