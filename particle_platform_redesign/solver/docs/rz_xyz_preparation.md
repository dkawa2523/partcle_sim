# 軸対称3D入力と直接3D sourceを準備する設計

本書は、静的RZ場を使うXYZ粒子軌道の入力準備について、採用した測度、変換の意味と拡張境界を説明します。
現行producerはRZの一定/P1密度、一定面放出rate、明示方位展開を実装し、同じcase publisherへ接続しています。
具体的なCLI・設定の正本は[source builder](../src/chamber_particles_tools/source_builder/README.md)、
sourceの保存契約は[case format](case_format.md)です。第3.5節の直接3D生成と第3.6節の時間変化rateは後続の採用設計で、現在の設定として受理しません。
基盤の目標と工程は[実装計画](../../implementation_plan.md)、module責務は[基盤設計記録](../../reviews/foundation_spacetime_design_2026-11-25.md)、
XYZ場参照・積分・回転面event・mesh近似誤差は[3D数値設計](rz_xyz_design.md)が所有します。
直接3Dデータと離散時刻fieldの入力・評価は[空間・時間場設計](spacetime_field_design.md)へ従います。
既に3Dのgeometry/fieldを読む処理を、本書の軸対称化や回転mesh生成へ経由させません。

## 1. 「2D結果を軸対称化する」を四つに分ける

同じ回転座標を使っても、次の処理は入力・成果物・保証が異なります。一つの変換flagで暗黙にまとめません。

| 処理 | 入力と出力 | 何を新しく仮定・生成するか |
|---|---|---|
| 背景場を回転体として参照 | RZ meshとscalar/vector場 → RZ canonical場。XYZの実stageで参照 | 軸対称性、基底、no-swirl条件。scalar値を増幅せず、通常は3D field配列も生成しない |
| 密度から粒子を生成 | 数密度・確率分布・面放出則 → realized source | 粒子数、測度、方位分布、速度・Z・物性・時刻のjoint law、weight、sampling identity |
| 既存粒子を方位展開 | 同定した一時刻のrealized rows → XYZ source | 各rowのtheta、欠けた方位速度の明示モデル、必要ならchild IDと親対応。元のweightの意味を保持 |
| 保存軌道を回転表示 | 2Dの保存path・status → 図・animation | 表示用コピーだけ。3Dの力、Brownian、壁接触を解いた結果にはしない |

元データがRZ軸対称解なのか、Cartesian XY解を回転させたいのかを最初に判定します。
後者は新しい軸対称近似問題の構成です。XY解の境界条件や力を回転しただけで元問題と同等にはなりません。
軸対称性の根拠がない場合は、その仮定と失う非対称性を明示し、入力変換の成功を物理的同等性へ読み替えません。

## 2. 入力の意味と正規化

### 2.1 必須の入力宣言

入力producerは次の意味を解決してから、既存のcanonical writer/publisherへ渡します。
以下はproducerが解決する意味です。YAML keyやschema番号を重複定義せず、上記の設定・保存ownerへ従います。

- 元fileのbytes/hash、dataset・solution/member・選択時刻・domain/side、元meshとfieldのID対応。
  COMSOL固有の抽出は外部adapterが担当し、通常clientへnative API依存を持ち込みません。
- 元座標、単位、原点、回転軸、軸の正方向、fieldの格納基底、scalar/vector/tensorの区別。
  初期対象の計算軸は既存global z軸です。別frameの解釈は入力側で明示変換し、coreへ任意frame機能を追加しません。
- 対象domain・穴・固体境界・axis・開口・part/material/group、geometryとfield supportの別指定。
- 入力値の意味：物理場、数密度、質量密度、電荷密度、確率密度、bin count、flux、計算粒子weight。
  源にしたい粒子種と、電子/イオンなど背景primitiveの粒子種も区別します。
- 出力の利用先：RZ場＋XYZ計算、source生成、表示surface、外部向け3D volume mesh、保存結果の表示。
  mesh exportの成功だけで実行可能なcaseとして出版しません。

現在の[csv_import](../src/chamber_particles_tools/csv_import/README.md)は選択済みnodal入力を変換するclientです。
mapping5ではfieldごとの静的入力と固定topologyのsnapshot列を既存の線形時間補間へ渡せます。
原点・座標基底の変換、任意CADからのmesh生成、source samplingを実行するものではありません。
同じsource builder内でも、CSVのrealized row読込み、`source-generate`による分布生成、`source-expand`による方位展開は別の操作です。
いずれも完成bundleを通常の`create/check/run`へ渡し、入力変換が軌道計算を開始することはありません。

### 2.2 正規化で変えるもの、変えないもの

geometry/layoutはSIのRZへ正規化します。負半径、異なる単位の混在、解釈不能なframeを、絶対値や定数offsetで修復しません。
signedな断面全体を半断面へ畳む必要がある場合は、軸対称な同値点・vector parity・重複node・境界対応を確認する別の変換です。
単に負のrを正へ変える処理とはしません。

元のnode/cell/edge IDは外部identityとして保持し、canonical IDへの対応を作ります。row番号をnative entity IDと扱いません。
mesh変更後も元IDを流用して同じnodeと装わず、transfer対応を新しい生成記録へ残します。
誘電体界面などsideに意味があるfieldを全材料で平均せず、粒子が参照する側を明示します。

温度や電位等のscalarは値を変えずに回転参照し、vectorは基底を変換します。
将来tensorを入力する場合は、\(Q=[e_r,e_\theta,e_z]\) を3×3の回転行列、\(T_{cyl}\) を(r,theta,z)基底の完全な3×3 tensorとして
`T_XYZ = Q T_cyl Q^T` とします。2Dの(r,z)成分だけの2×2 tensorからは、theta-theta成分やthetaとの混合成分を復元できません。
完全な入力または明示したclosureが必要であり、軸対称性だけを根拠に不足成分を0で埋めません。等方tensorのtheta-theta成分も一般に0ではありません。
vectorの三列化やscalar扱いで代用しません。現行canonical/physicsへtensor対応が追加されたわけではありません。
vector成分の偏微分と物理tensorは区別し、基底の位置微分を無視しません。

## 3. 分布生成に使う測度

### 3.1 場の値と積分量

局所の体積数密度を \(n(r,z)\,[\mathrm{m^{-3}}]\) とすると、回転後も同じ位置の密度値はnです。
粒子の存在量を求める時に、\(dV=r\,dr\,d\theta\,dz\) を使います。全周一様なら

\[
M=2\pi\int_{\Omega_{RZ}} n(r,z)r\,dr\,dz,\qquad
p_{RZ}(r,z)={2\pi r n(r,z)\over M}.
\]

したがって、nの値へさらに `2*pi*r` を掛けたfieldを体積数密度として保存しません。
この積分測度は[COMSOL公式の軸対称積分説明](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_results.37.025.html)
とも対応します。ただし同資料は、個々のexport量にJacobianが含まれることを一括保証するものではありません。

| 与えられた量 | 生成・集計時の扱い |
|---|---|
| 局所数密度n、単位1/m³ | 選択体積で \(n\,dV\) を積分し、正規化した確率で位置を生成 |
| 全周積分済みのRZ確率密度、単位1/m² | その確率測度を使う。再度 `2*pi*r` を掛けない |
| 面数密度σ、単位1/m² | 初期表面人口は \(\int\sigma r\,ds\,d\theta\) から決める |
| 面放出fluxJ、単位1/(m² s) | 放出数は \(\int J r\,ds\,d\theta\,dt\)。既にfluxなら法線速度を再度掛けない |
| binの粒子数・weight合計 | 元binの体積・面積・時間・方位範囲と正規化を確認して使う。nodal密度と同一視しない |
| 質量密度・電荷密度 | 指定した粒子種・質量・電荷分布なしに粒子数へ変換しない。符号付き電荷密度をabs/clipで確率にしない |
| realized rowのmodel weight | 元rowが表す測度・全周範囲を保持。物理数、規格化確率、任意計算weightを区別 |

密度からfluxを作るには、速度分布と面を横切る粒子の定義が別途必要です。
元量が既に回転・積分済みか分からなければ、単位や名前だけで推測せず、生成に必要な意味を未解決として残します。

### 3.2 RZ数密度からのinternal source

選択領域を、正の測度を持つRZ cellへ分けます。cellごとの
\(M_c=2\pi\int_c n(r,z)r\,dA\) を求め、\(M_c/\sum_cM_c\) でcellを選びます。
cell内でもn rに比例する分布を使い、断面内の一様位置をそのまま一様体積位置と扱いません。

面積Aの三角形に非負半径 \(r_i\) と非負nodal P1数密度 \(n_i\) がある場合、barycentric積分から

\[
V_c=2\pi A{r_0+r_1+r_2\over3},\qquad
M_c={\pi A\over6}\left[(\sum_i n_i)(\sum_i r_i)+\sum_i n_i r_i\right]
\]

を得ます。後式はrとP1 nの積である二次式の積分です。nを重心で一度評価し、体積を掛けるだけでは一般に同じ値になりません。

このP1条件での具体的な生成案は、非負の有限mixtureです。
順序付き頂点組(i,j)を \(n_i r_j(1+\delta_{ij})\) に比例して選び、
\(\alpha_k=1+\delta_{ki}+\delta_{kj}\) のDirichlet barycentric座標を生成します。
位置を \(\sum_k\lambda_k(r_k,z_k)\) とすると、その密度はn rに比例します。
これはDirichlet密度 \(\prod_k\lambda_k^{\alpha_k-1}\) と三角形の積分からの導出です。
[NumPy公式のDirichlet分布の定義](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.dirichlet.html)
は分布の参照であり、このproducerの実装・検証済み証拠ではありません。

密度が一定の場合は、頂点iを \(r_i/\sum_jr_j\) で選び、対応するparameterだけ2、他を1とするDirichlet分布でも構成できます。
独立oracleには面積一様proposalをn rの保守的な上界でrejectionする方法と解析momentを使えます。
実装では正規化・累積和・CDF・有限性の丸めを確認し、生成後にsupport外点をnearestやclampで修復しません。

Q1やregular bilinear場へこのP1式を流用しません。物理写像のJacobian、r、nを含めた積分と正のsample分布を閉じます。
Q1をP1へ変換するならfield表現の変更としてtransfer誤差を測り、runtimeのQ1を勝手に三角形へ置換しません。
source領域とfield supportが異なる場合は、対象の交差領域を定義して積分・samplingします。
必要なregionを作れないまま、欠損を0とすることで別の分布へ変更しません。

### 3.3 方位・速度・物性・放出時刻

現行の生成profileは明示角度区間内の一様方位、一定Cartesianまたは円筒三成分速度、固定のZ・独立物性を扱います。
populationは一つのrelease時刻、一定surface emissionは宣言区間内の一様releaseです。
以下の一般的な条件付きjoint lawや非一定時間rateは、このprofileへ黙って置換せず、個別のproducer拡張として扱います。

軸対称sourceなら \(\theta=2\pi U\) を使えます。局在sourceは宣言した条件付き分布
\(p(\theta\mid r,z,v,Z,material,t)\) を保持します。全周一様は、背景場が軸対称という理由だけでは選びません。
方位を層別化する場合はangular quadrature/stratified samplingであることを記録し、iid標本として分散を推定しません。

ここで \(p_\theta=p(\theta\mid r,z)\) は、速度・Z等を積分した規格化済みの方位周辺分布とします。
全周の人口Mを保って局在した \(p_\theta\) へ再配分する場合、局所のsource数密度は \(2\pi p_\theta n\) へ変わります。
一方、元の局所密度nを保ったまま幅 \(\Delta\theta\) のsectorだけを源にする場合は、
\(M_{sector}=\Delta\theta\int n r\,dr\,dz\) へ人口も減ります。
全人口の再配分と角度領域の制限を選択時に区別し、theta条件だけ変えて局所密度と全人口の両方が不変とは扱いません。

位置だけの密度nから、速度・Z・mass・各半径・排除体積・material・release時刻は求まりません。
それらのjoint rowは別の実現入力または明示したlawから生成します。背景gas densityを粒子物性へ流用しません。
2D sourceに方位速度がない場合、`v_theta=0`は再現した観測ではなく新caseの仮定です。
方位速度を与える場合は符号・単位・相関を指定し、XYZ速度への変換は3D数値設計に従います。

release時刻も独立一様と仮定しません。空間と時間のrateが分離可能な時だけ別々に生成できます。
一般のJや発生rateでは空間・方位・時刻をjointに扱います。静的背景場でも時刻の異なるreleaseは可能であり、
背景場の時間変化とは別の入力です。

計算粒子数Nは利用者が指定する正の整数です。密度・人口から物理粒子数のPoisson realizationを暗黙に生成しません。
\(M=\sum_cM_c>0\) をN個の等weight計算粒子で表す場合、物理数を表すと明示したweightは \(M/N\) です。
Mは入力が表す選択時刻の人口、または明示した発生rateを選択時間域で積分した放出人口であり、Nと別の量です。
確率として規格化する場合の1/Nと混同しません。元の物理rate・人口がなければ、物理数のweightを作ったとはしません。
N>0なのにM=0、負の数密度、非有限値、未取得の必須物性は生成errorとし、epsilon floorやゼロweight行で補いません。

### 3.4 回転面のsurface source

surfaceは回転facetの面積測度とfacet内parameterを使います。
RZ母線の端点半径を \(r_0,r_1\)、長さをLとすると、全周回転面積は \(\pi L(r_0+r_1)\) です。
一様面積分布ではこの面積でfacetを選びますが、facet内parameterλは一般に一様ではありません。
\(r(\lambda)=r_0+(r_1-r_0)\lambda\)、\(\bar r=(r_0+r_1)/2>0\) に対して

\[
F(\lambda)={r_0\lambda+(r_1-r_0)\lambda^2/2\over\bar r},\qquad
\lambda={2U\bar r\over r_0+\sqrt{(1-U)r_0^2+Ur_1^2}},\quad U\in(0,1)
\]

を使えます。正面積・有限性、ゼロ半径端点、CDF再代入と解析momentを独立に確認します。
極端な半径でのoverflow等を含む安定評価もproducerの責務であり、式をそのままcopyしただけで検証済みとはしません。
非一様σ/Jではその値も掛けた面積・時間測度でfacetとfacet内位置を選び、方位分布を別に解決します。
surface位置の正本はfacet ID・strict-interior parameter・実現済みtheta、速度はXYZです。
coreは位置を一度復元し、samplingを行いません。描画用triangleのIDをcanonical facet IDとして渡しません。

現行source builderは、入力設定とcanonical sourceのstate basis、位置encodingを明示して読みます。
geometry RZのままXYZ internal rowまたはfacet/parameter/theta rowを渡し、publisherと共通prepareがmotionとの適合を確認します。
粒子源を読む段階でgeometry座標だけから新motionを推測せず、run recipeとsourceで矛盾したbasisを拒否します。
canonical4のsource metadataと現在の単一reader/writerを使い、旧形式の互換経路は持ちません。

通常の有限な体積・回転面密度では、axis線自体は零測度です。一方、既に有限weightを持つ軸上のrealized point sourceは
別の離散測度なので `2*pi*r=0` で消しません。内部sourceのXYZ位置を使い、XYZ速度を明示します。
軸上位置のために任意thetaは不要です。特異なline/point発生則は、有限nodal密度で代用せず別のsource modelとして宣言します。

### 3.5 native 3Dの体積・面分布：後続設計

直接3Dの最初の輸送経路は実現済みXYZ rowで閉じ、密度から生成する経路を同じsource_builderへ段階的に接続します。
生成の初期受理域は、[native 3Dのdomain条件](spacetime_field_design.md#42-native-3dのdomainと空間basis)を満たす
tet4の非負P1体積数密度、oriented tri3上の非負P1面数密度、および各cell/facetで一定の非負密度です。
これらはsource生成用入力の制限です。cell-associatedなruntime物理場や、任意高次・Q1・hex上の密度に
同じsampling式を提供する宣言ではありません。異なる表現は明示transferまたは固有の積分・samplingを閉じてから追加します。

tetの体積を \(V_c>0\)、頂点数密度を \(n_i\,[\mathrm{m^{-3}}]\)、
triの面積を \(A_f>0\)、頂点面数密度を \(\sigma_i\,[\mathrm{m^{-2}}]\) とすると、人口は

\[
M_c=\int_c n\,dV={V_c\over4}\sum_{i=0}^{3}n_i,\qquad
M_f=\int_f\sigma\,dA={A_f\over3}\sum_{i=0}^{2}\sigma_i.
\]

native 3DではCartesianの体積・面積測度を使い、ここへ \(2\pi r\) を掛けません。
正の人口でcell/facetを選び、その内部では次の有限mixtureを使います。
頂点iをtetなら \(n_i/\sum_jn_j\)、triなら \(\sigma_i/\sum_j\sigma_j\) で選び、
\(\alpha_k=1+\delta_{ki}\) のDirichlet barycentric座標を生成します。
\(X=\sum_k\lambda_kX_k\) は、それぞれP1密度に比例する数学的に正確なsample lawです。
これは一様simplex密度に対する \(E[\lambda_i]=1/4\) または1/3と、parameter一つを2にした
Dirichlet密度が \(\lambda_i\) に比例することから導きます。一定密度なら全parameterが1の一様simplex生成で退化できます。

ゼロ人口のcell/facetは選択しません。全人口 \(M>0\) と利用者指定Nから、物理数weightは第3.3節の \(M/N\) を使い、
sampling確率へ入れた密度をweightへ再度掛けません。有限性・正規化・累積和・barycentricの丸め・supportを確認し、
surface位置はcanonical tri3 IDとstrict-interiorな二自由度barycentricを正本、速度はXYZとして出版します。
不確定な境界点をclampしたり、描画triangleを計算facetとして流用したりしません。

この密度経路は、明示した一時刻の人口分布を生成します。体積数密度の時刻列から出生rateは求まりません。
継続発生には、次節の体積発生rateまたは面fluxと、その空間・時間のjoint lawを別の入力として使います。
密度snapshotを時刻ごとの独立releaseへ読み替えません。

### 3.6 離散時刻の発生rateからreleaseを生成する：後続設計

時間付きsource生成の初期案は、固定tet4/tri3または固定RZ cell/facet上の非負rateを、
一つのsource固有の有限かつ狭義単調増加の時刻列で区分線形に与える経路です。
volumeの発生rateは \(g\,[\mathrm{m^{-3}s^{-1}}]\)、surfaceの放出fluxは
\(J\,[\mathrm{m^{-2}s^{-1}}]\) と宣言し、選択した放出時間域を全て覆う入力を必要とします。
空間表現は前節の非負P1/定数と、RZで以下に定める表現に限定します。
背景fieldのsnapshot時計とは別のsource入力であり、任意の不連続・周期・高次rateやmoving meshへは拡張しません。

native tetの頂点rate \(g_i(t)\) とtriの頂点flux \(J_i(t)\) について、各cell/facetの総rateは

\[
R_c(t)={V_c\over4}\sum_{i=0}^{3}g_i(t),\qquad
R_f(t)={A_f\over3}\sum_{i=0}^{2}J_i(t).
\]

RZ volumeでは第3.2節の積分・mixtureのnをgへ置き換え、\(2\pi r\) を含むrateを求めます。
方位lawとsector人口は第3.3節に従い、全周人口の再配分と、元rateを保つsector制限を区別します。
回転surfaceは第3.4節の面積測度を使います。facet一定Jなら同節のCDFをそのまま使い、
facet内P1の \(J(\lambda)=J_0(1-\lambda)+J_1\lambda\) を許す場合は

\[
R_f(t)={\pi L\over3}\left[(J_0(t)+J_1(t))(r_0+r_1)+J_0(t)r_0+J_1(t)r_1\right]
\]

です。このfacet内の位置は、二頂点の順序付き組(i,j)を \(J_i(t)r_j(1+\delta_{ij})\) に比例して選び、
\(\alpha_k=1+\delta_{ki}+\delta_{kj}\) の二成分Dirichlet座標から生成します。
これによりJとrの積に比例する位置lawを得ます。一様λの生成や、Jへ面積を一度掛けただけの位置lawでは代用しません。

geometryが固定でnodal rateが区分線形なので、これらの積分rateも各時刻区間で線形です。
一つのcell/facetと時刻区間 \([t_k,t_{k+1}]\) について、幅 \(h=t_{k+1}-t_k>0\)、
端点総rate \(R_0,R_1\ge0\)、\(\bar R=(R_0+R_1)/2\) とすると、放出人口は \(M_{ck}=h\bar R\) です。
全cell/facetと全選択時刻区間から \(M_{ck}/M\) で組を選び、\(M_{ck}=0\) の組は選択しません。
部分時間域を選ぶ場合は、その端点のrateを同じ線形lawで評価し、積分域を明示して切り出します。

選んだ組では \(U\in(0,1)\) として、時間fractionとrelease時刻を

\[
s={2U\bar R\over R_0+\sqrt{(1-U)R_0^2+UR_1^2}},\qquad
t=t_k+hs
\]

で生成します。これは \(F(s)=[R_0s+(R_1-R_0)s^2/2]/\bar R\) の逆CDFです。
\(R_0=R_1>0\) ならs=U、片側端点だけ0でも同じlawへ退化します。
次に同じsでnodal rateを補間し、その時刻に条件付けた前節のP1 mixture、RZ volume mixture、
または上記surface mixtureから位置を生成します。時刻を先に一様生成して位置と独立に選ぶ方法ではありません。

この構成は宣言した区分線形rateの時空間測度に対応する数学的lawです。
実装ではrateをscaleしてから二乗・平方根を評価する等、overflow/underflowを避ける安定評価、
CDF再代入、積分人口・選択確率・時刻と位置の丸め、全時間coverageを確認します。
式をそのままcopyして生成済みとせず、表現不能な正の人口や非有限値をfloor/clampで修復しません。
総放出人口 \(M=\sum_{c,k}M_{ck}>0\) を利用者指定N個で表すphysical weightは \(M/N\) です。
これは発生intensityを表す計算粒子のrealizationであり、物理粒子数やarrivalをPoisson過程として生成したとは扱いません。

速度・charge・物性は \(p(v,Z,m,\ldots\mid X,t,source)\) として明示したjoint lawまたは実現入力から結びます。
面fluxへ法線速度を再度掛けず、密度からこの条件付きlawを推定しません。
source producerがID/release/位置/速度/Z/物性/weightを一度realizeして同じpublisherへ渡し、
coreはrelease時刻に再samplingしません。上記以外の時空間rateは固有の積分・samplingと独立確認を閉じてから追加します。

## 4. 既存粒子rowと保存軌道の扱い

### 4.1 一時刻のrowをXYZ sourceにする

一つの親rowから一つのXYZ rowへ写す場合も、新しいcaseのsourceとして、選択時刻・cohort・方位・欠けた自由度の仮定を記録します。
同じ整数IDは、3Dでも同じ物理軌道が得られる保証ではありません。
一対多に展開する場合はstableで一意なchild IDを作り、parent ID・child indexとの対応を保持します。
親IDを複数のcanonical rowへ繰り返し書き込みません。

親weight Wが全周の人口/確率を既に表している場合、子のweightは \(\sum_kw_k=W\) とします。
各theta区間の確率質量を \(p_k\) とするquadratureなら \(w_k=Wp_k\)、このquadratureでは等質量分割の場合にW/Kです。
一方、各childのthetaを目的の分布そのものからiidに生成するMonte Carlo表現なら、非一様な方位分布でも等weight W/Kを使えます。
この場合はsampling確率へ既に方位lawが入っているため、さらに \(p(\theta)\) をweightへ掛けません。
このWへ再度 `2*pi*r` を掛けません。元weightが断面長さ当たり等の別量なら、先にその測度を明示して変換します。
固定Wの複製数Kを増やす操作と、物理sourceの発生量を増やす操作は別です。
その新sourceを実際に3D計算する場合、childごとのruntime乱数が独立でも、元のparent状態を共有する標本構造は残ります。
分布の不確かさを評価する時は、方位sampling、共通parent、独立な輸送乱数の寄与を区別します。

新sourceに保存frameを使う場合は、どの時刻のどのlifecycleを初期人口とするかを選びます。
active rowを新caseの初期状態とする処理は、元のcheckpoint/resumeと同じではありません。
原runのRNG・accepted path・departure状態まで復元したとは扱わず、新run identityを発行します。
元snapshot時刻をt_s、新しい配置時刻をτとし、初期人口なら `τ = case.start_s` として全選択rowの新release時刻へ設定します。
絶対時計を維持する場合は `τ = t_s = case.start_s`、時計を移す場合は `t_new = t_old - t_s + τ` の対応を記録します。
指定時刻に注入する新cohortとして使う場合も、そのτを明示します。元の出生/release時刻をsnapshot位置の新releaseへ流用しません。
元出生時刻は、取得できた場合に履歴/年齢の根拠として保持します。将来の時間場も移すなら、その時計・位相との対応を別途確認します。
これは、元のrelease records自体を変換してその放出scheduleを保持する経路とは異なります。
stuck等を暗黙にactiveへ戻さず、再放出を求めるなら別の物理仮定として扱います。
同じ粒子が複数frameに現れるoccupancy記録を、frame数だけ独立releaseにしてはいけません。

### 4.2 軌道の回転表示

表示用回転は一つのparent trackに共通の基準thetaを適用します。
各frameでthetaを引き直すと、保存されていない方位運動や位置跳躍を捏造します。
線は既存のevent・欠損・statusの区切りを保持し、unknown区間を連結して壁反射を作りません。

RZの \(r\ge0\) 半断面を一定thetaで回した図は、chart上の幾何表示です。axis fold後のCartesian側はそれだけでは分かりません。
元のmeridionalモデルをCartesian平面へ埋め込んだpathとして復元する場合は、別途取得できたsigned chartまたはaxis crossingの向き/偶奇を使い、
基準thetaへ必要なπの反転を位置とvectorの両方へ適用します。保存点だけから未観測のcrossingを推測しません。
情報がない場合は半断面の回転表示と明示し、連続XYZ軌道やaxisでの壁反射を復元したとは扱いません。

表示コピーK本は独立したK粒子の計算結果ではありません。元の粒子数・weight・母集団を保持し、
表示数を停止数やMonte Carloの独立標本数へ加算しません。
この出力はview/export artifactとし、solverが生成したXYZ resultや3D qualificationの入力へ偽装しません。

## 5. メッシュ生成を三種類に分ける

### 5.1 RZ計算meshを再利用・生成する

既存の選択済みRZ meshが有効なら、そのtopologyを再利用します。XYZ粒子のために3D volume meshを作り直す必要はありません。
geometryとfield layoutの対応条件は現行prepareの制限を継承し、将来の異mesh対応を暗黙に提供しません。

輪郭・点群しかない場合は、名前付き外周/穴/axis/開口/partと対象domainを解決してからRZ meshを生成する入力処理が必要です。
点群へ単純にDelaunay分割して、穴や固体を流体cellに含める方法は採用しません。
外部mesherを使う場合は、その版・設定・入力形状・生成topologyとID対応をproducerに束縛します。
coreで任意CADを修復したり、run中にremeshしたりはしません。

RZをremeshした場合は、場を新しいlayoutへ明示転送します。旧node番号のまま値をcopyせず、
support、side、単位、基底、元の空間補間とoff-node差、正値性、必要なgradient/依存fieldの整合を確認します。
形状近似誤差と場転送誤差を粒子dtへ押し付けません。現在のcacheはfield表現の変換であり、geometry remesherとは別です。

### 5.2 表示・外部出力用の回転surface

RZ境界をtheta方向に分割して、XYZ頂点・surface triangle・元facet/part/boundary対応を生成します。
用途は3D表示、surface export、選択した外部consumerへの形状受渡しです。
表示解像度を変えても、RZ-XYZ計算で使う解析的な回転面とfirst hitは変えません。

全周のseam、axisでのring縮退、triangleの向き、穴、開口、group ID、表示normalを扱います。
表示のためのcapを物理壁として追加しません。細分化と誤差・容量の関係は[3D数値設計](rz_xyz_design.md)へ従います。
表示surfaceが閉じていることだけで、元の物理領域・field support・体積meshの妥当性を認定しません。

### 5.3 条件付きの完全3D volume mesh

非対称入力、外部3D解析、完全3D solver等のconsumerが必要な場合に、別の入力producerとして生成します。
RZ triangleの回転sweep、axisを含むcellの非縮退分割、共有面で整合したtet化、
全周seam、volume Jacobian、boundary/material/part対応とfield転送を同時に閉じます。
詳細な数値・topology条件は3D数値設計へ集約します。

このproducerの成果物は、consumerが読むmesh・fieldと生成receiptです。
現行canonicalとcoreは3D volume cellを読めないため、外部向けmesh exportを現在実行可能なcaseとして出版しません。
完全3Dの入力形式・locate/support・面eventを実装した後に、その同じcase publisherへ接続します。
RZ-XYZの初期対象にこのmesherを必須依存として加えず、要求された外部mesh生成自体は条件付き工程として残します。

## 6. 生成物・identityと3D特有の処理

現行module所有者と受渡しは[architecture](../../architecture_proposal.md)が所有します。未実装拡張の配置案は基盤設計記録と区別します。
準備処理が発行するreceiptには、入力bytes/hash、解釈した測度、domain/side、座標変換、source生成則・seed/revision、
生成数/weight合計、ID対応、geometry/layout/fieldのlogical identity、依存生成物、外部mesh設定を残します。
case出版は既存のcanonical writerと同じcheckを使い、別のrunnable形式や第二validatorを作りません。

samplingの乱数は入力producerの再現identityです。runtime Brownian/wallのdrawやworker順に依存させません。
同じ確定sourceをruntimeで再samplingせず、生成アルゴリズム変更・mesh変更・新しいseedは新しい入力として識別します。
大量のparent/child対応はrow単位の生成artifactへ置き、provenance JSONや結果contextへ全初期配列を重複保存しません。
対応表を別途渡さない結果でも、少なくとも計算時の一意ID・source名/ID・source生成identityは解釈できます。

3D固有の処理は、位置/vector/tensorの回転、軸の正則性、回転面event、方位速度、3D散乱/noise、
sourceの測度、XYZ永続列、回転surfaceのtopology、sector集計に分けます。
共通する回転式は座標ownerへ置き、source/mesh/force/viewの各所へ別の符号規則を作りません。
回転面の面積、数密度の体積積分、表示triangleの面積は、目的と離散化が違う量として扱います。

将来の時間場でも固定RZ topologyは再利用できますが、場の時刻選択・依存係数・source rateの時刻はそれぞれ明示します。
field snapshotをsource releaseとして解釈せず、theta meshを細かくして時間の解像度を上げたとはしません。

## 7. 確認の構成と残る条件

一定/P1のRZ体積・回転面生成、親子weight、sourceから公開計算・case不要consumerへの利用は、
既存verificationと公開scenarioで確認しています。実際の条件・実行と未確認は[実装記録](../evidence/rz_xyz_2026_11_26/README.md)へ束縛します。
次表は独立確認の役割です。直接3Dと時間変化rateの行は後続設計の受入条件であり、現行実装の成功証拠ではありません。

| 対象 | 独立に確認する内容 |
|---|---|
| 意味・単位 | scalar値不変、Jacobianの二重適用拒否、数密度/flux/bin count/符号付き密度の違い、XY→RZ近似の明示 |
| 体積分布 | 高さHのannulusで \(V=\pi(R_o^2-R_i^2)H\)、\(F(r)=(r^2-R_i^2)/(R_o^2-R_i^2)\)、\(E[r^2]=(R_i^2+R_o^2)/2\) |
| P1生成 | 上記のcell積分、非一定n/rの解析moment、独立rejection reference、field/support境界、ゼロ人口・負値の拒否 |
| 後続：native 3D生成 | tet/triのP1人口積分、barycentric一次・二次moment、一定密度への退化、独立一様proposalからのrejection、weight合計とstrict-interior surface encoding |
| 後続：時間変化rate | 時空間人口積分、一定/片側0/変動rateの時間CDF、時刻条件付き位置moment、RZ面のJ*r測度、物理weight合計、densityとrateの誤用拒否 |
| 表面分布 | cylinder/frustum/平面annulusの解析面積、facet内CDF、非一様σ/J、時間を含む放出量 |
| identity | 一対多の一意child ID、親子weight合計、joint物性/速度の保持、同じ入力と生成identityの再現 |
| 退化・保存path | 軸上の明示point weight保持、同ID複数frameの重複release拒否、固定thetaのtrack表示と欠損区切り |
| mesh | RZの穴・axis・開口、surface seam/向き/ID、volumeの非縮退cell・共有面・体積、field transferと3D consumerの受理範囲 |
| 公開利用 | 自前2D入力の解釈→source生成→同じcase出版→check/run→結果だけのXYZ/sector/RZ解析。表示のみの経路も独立に確認 |

field転送、source Monte Carlo、angular quadrature、surface/volume mesh近似、粒子dt、event局在、
Brownian path/ensembleの誤差を別々に評価します。
回転コピー数やmesh分割数を増やすことを、実粒子数や独立確率実現数を増やすことと混同しません。
現行生成profileの確認を、任意joint law、非一定Q1密度、直接3D volume meshや時間変化rateの実装・精度へ広げません。
設定・入出力契約は現行owner文書、実行・性能・科学的主張は対応する記録が所有します。
旧新の使い方を並存させず、元の観測・実験・履歴データは説明更新を理由に削除しません。
