# 3D化（RZ場＋XYZ粒子）の技術的拡張内容と計算コスト

作成日：2026-12-07。対象は現行の `axisymmetric_rz_xyz` profile（静的な軸対称RZ場の中をXYZで動く粒子）です。
本書は説明用の要約で、仕様の正本ではありません。式・数値規則・形式は各owner文書、実行値は各実行記録が所有します。

- 数値の出所は三種類あり、本文で区別します。
  - **実測**：50,000粒子のケースA/P（[実行記録](../solver/evidence/spot_ap_50000_2026_11_26/README.md)）と512/4,096粒子の測定（[配布レビュー](../solver/evidence/rz_xyz_2026_11_26/distribution_review.md)）。
  - **planner外挿**：solver自身のメモリ計画関数 `plan_cpu_memory` に、実測runの入力を粒子数だけ変えて渡した値。プロセスRSSの実測ではありません。
  - **概算**：未実装の直接3D meshについて、本書で置いた単純な仮定からの見積り。
- 図と数値は [make_figures.py](rz_xyz_3d_extension_report_2026-12-07_figures/make_figures.py) で生成し、値は [figure_data.json](rz_xyz_3d_extension_report_2026-12-07_figures/figure_data.json) に保存しています。
- 9節の空間メッシュ・空間分布の図は [make_spatial_figures.py](rz_xyz_3d_extension_report_2026-12-07_figures/make_spatial_figures.py) で保存済みの入力・結果から描画し、値は [spatial_figure_data.json](rz_xyz_3d_extension_report_2026-12-07_figures/spatial_figure_data.json) に保存しています。

## 1. 要点

| 観点 | 結論 |
|---|---|
| 何を3D化したか | 粒子の位置・速度だけを2成分から3成分へ拡張。形状と背景場はRZ（2D）のまま参照する |
| 3D mesh | 計算には作らない。回転面は解析的に扱い、三角形meshは表示・交換用だけ |
| メモリ | 同じケースA（50,000粒子・8 worker）で計画値 946 MB → 985 MB（+4.1%）。場と形状の配列は増えない |
| 計算時間 | 同条件の実測で 2D 771 s → 3D 363 s（ケースA）。3Dが一般に速いという意味ではない（4.3節） |
| 結果サイズ | 同条件で 349 MB → 437 MB（+25%）。frameとeventの位置・速度列が3成分になるため |
| 未対応 | 直接3D mesh／場、XYZの時間依存場、swirl、有限半径接触、周期境界 |

## 2. 配列化：どこが2列から3列になったか

### 2.1 変わった配列と変わらない配列

| 区分 | 配列（所有module） | 2D（RZ） | 3D（XYZ） |
|---|---|---|---|
| 形状 | 節点 `nodes_m`、cell `tri3`、境界 `line2`（geometry） | (節点数, 2) | 変更なし |
| 背景場 | scalar (節点数, 1)、vector (節点数, 2)（fields） | RZ成分 | 変更なし。3D格子へ複製しない |
| 粒子state | 位置・速度（dynamics `ParticleState`） | (N, 2) | (N, 3) |
| 粒子state | 電荷数Z、質量、各径、lifecycle、ID | (N,) | 変更なし |
| stage評価 | 場のvector pack（dynamics／physics runtime） | 入力2成分＝stage 2成分 | 入力2成分 → stage 3成分へ一度だけ変換 |
| 積分 | 位置・速度のstage、dense path制御点（integrators） | (slab, 2)、(slab, 4, 2) | (slab, 3)、(slab, 4, 3) |
| Brownian | joint OU増分、条件付きtree（stochastic） | 2成分 | 3成分（6×6共分散） |
| event | hit位置・法線・速度（events／boundaries） | 幅2 | 位置・法線は幅3、RZ queryは幅2のまま |
| 保存 | final・frame・probe・event・checkpointの位置／速度列（output） | 幅2 | 幅3。state幅と基底をcontextに保持 |
| 粒子源 | internal行、surface行（sources） | RZ位置・2成分速度 | XYZ位置または facet／parameter／方位角、3成分速度 |

場の評価は、stage位置から `r = hypot(x, y)` を求めて既存のRZ samplerを呼び、no-swirl vectorを
`A_xyz = A_r (x/r, y/r, 0) + A_z (0, 0, 1)` へ写します（[3D数値設計](../solver/docs/rz_xyz_design.md) 1節）。

### 2.2 1粒子あたりのbyte数（実測runの計画値）

![図1](rz_xyz_3d_extension_report_2026-12-07_figures/fig1_bytes_per_particle.png)

| 配列群 | 2D [byte] | 3D [byte] | 比 | 規模の決まり方 |
|---|---:|---:|---:|---|
| 常駐state | 101 | 133 | 1.32 | 全粒子数 N |
| 粒子schedule | 128 | 144 | 1.12 | N |
| 出力buffer | 73 | 89 | 1.22 | N |
| replay work | 50 | 66 | 1.32 | N |
| 物理runtime | 34 | 42 | 1.24 | N |
| stage合成work | 261 | 589 | 2.26 | slab（同時に進める粒子数） |
| proposal replay | 171 | 211 | 1.23 | slab |
| release work | 64 | 160 | 2.50 | slab |
| Brownian tree work | 1,152 | 1,440 | 1.25 | slab（adaptive最大depth 5） |
| event work | 1,648 | 2,194 | 1.33 | slab |
| proposal scratch | 2,048 | 2,048 | 1.00 | slab |
| event staging | 624 | 744 | 1.19 | event 1行あたり |

Nに比例する常駐配列の合計は 386 → 474 byte／粒子（1.23倍）です。scratch類はslab（この実行では1,563粒子／worker）で上限が決まり、Nには比例しません。

## 3. メモリの増加想定

### 3.1 50,000粒子・8 workerの内訳（実測runの計画値）

![図2](rz_xyz_3d_extension_report_2026-12-07_figures/fig2_memory_plan_composition.png)

| 内訳 | 2D [MB] | 3D [MB] | 増加の理由 |
|---|---:|---:|---|
| 形状query scratch（親＋worker分） | 336 | 336 | RZ候補探索を再利用するため不変 |
| worker私有scratch・受渡し | 405 | 428 | stage・event・treeの幅が3成分 |
| 粒子数に比例する配列 | 85 | 94 | state・schedule・出力列が3成分 |
| 場・形状・入力・writer | 16 | 17 | source行の列追加のみ。場は 2.3 MB のまま |
| 安全余裕（12.5%） | 105 | 109 | 上記合計に比例 |
| **合計** | **946** | **985** | **+4.1%** |

この規模では worker数で決まる固定分（query scratchと私有scratch）が全体の約8割を占めます。MBは10⁶ byteです。

### 3.2 粒子数を変えた場合（planner外挿）

![図3](rz_xyz_3d_extension_report_2026-12-07_figures/fig3_memory_vs_particles.png)

| 粒子数 | 2D・1 worker | 3D・1 worker | 2D・8 worker | 3D・8 worker |
|---:|---:|---:|---:|---:|
| 1,000 | 75 MB | 77 MB | 777 MB | 778 MB |
| 10,000 | 141 MB | 158 MB | 808 MB | 816 MB |
| 50,000 | 435 MB | 520 MB | 945 MB | 984 MB |
| 100,000 | 568 MB | 685 MB | 1.12 GB | 1.19 GB |
| 1,000,000 | 1.08 GB | 1.30 GB | 2.21 GB | 2.51 GB |

- 入力はケースA（7,752節点、27 field、Brownian＋連続帯電）で、粒子数だけを変えています。50,000粒子・8 workerでの再現値は 984 MB で、記録値 985 MB との差はプロセス共有領域のpage境界分です。
- 10万粒子を超えた領域の増分は、3Dで約0.68 kB／粒子（1 worker）、約1.46 kB／粒子（8 worker）です。2Dはそれぞれ約0.57、約1.21 kBです。
- 1 workerの曲線が途中で折れるのは、slabが上限に達するまでscratchも粒子数とともに増えるためです。
- これは solver所有配列の予測peakです。Pythonインタプリタ・JIT・OSの分は含みません。実測では、JIT cacheが空の初回に親プロセスのpeak RSSが 615〜968 MB、cache済みで 154〜245 MB でした（512／4,096粒子）。

## 4. 計算コスト

### 4.1 実測：50,000粒子（ケースA/P、8 worker、h = 0.5 µs、30 ms）

![図4](rz_xyz_3d_extension_report_2026-12-07_figures/fig4_measured_cost.png)

| 項目 | A・2D | A・3D | P・2D | P・3D |
|---|---:|---:|---:|---:|
| 実行時間 [s]（起動・出力込み） | 771 | 363 | 797 | 370 |
| 受理した粒子区間数 [万] | 8,334 | 7,453 | 8,265 | 7,389 |
| 1区間あたり [µs] | 9.3 | 4.9 | 9.6 | 5.0 |
| 壁event数 | 91,958 | 90,334 | 92,100 | 90,582 |
| 軸fold回数 | 8,534 | 0 | 8,566 | 0 |
| event細分回数 [万] | 312 | 27 | 313 | 27 |
| event細分の最大depth | 38 | 10 | 38 | 10 |
| 結果directory [MB] | 349 | 437 | 350 | 437 |
| 停止／流出 [粒子] | 44,086／5,914 | 43,055／6,945 | 44,221／5,779 | 43,269／6,731 |

### 4.2 実測：小規模（512／4,096粒子、解析入力）

| 計算 | 粒子数 | worker | JIT cache | load〜open [s] | 計画メモリ [MB] | 親peak RSS [MB] |
|---|---:|---:|---|---:|---:|---:|
| 円筒へのhit | 512 | 1 | 空 | 56.7 | 62 | 615 |
| 円筒へのhit | 512 | 1 | 済 | 1.3 | 62 | 154 |
| 円筒へのhit | 4,096 | 1 | 済 | 1.1 | 78 | 166 |
| 円筒へのhit | 4,096 | 2 | 済 | 3.7 | 319 | 198 |
| 三成分joint OU | 512 | 1 | 空 | 132.7 | 64 | 968 |
| 三成分joint OU | 512 | 1 | 済 | 7.4 | 64 | 231 |
| 三成分joint OU | 4,096 | 1 | 済 | 7.2 | 95 | 245 |
| 三成分joint OU | 4,096 | 2 | 済 | 11.1 | 328 | 199 |

小規模では初回のJITコンパイル（約1〜2分）とprocess起動が支配的で、2 workerのほうが遅くなります。

### 4.3 読み方と見積り

- **3Dが速かった理由**：2Dは軸を跨ぐたびにmeridional foldが入り、その近傍でeventの細分が増えます（312万回、最大depth 38）。3Dは軸を連続に通過するため細分が27万回で済みました。全時間差の原因をprofilerで分離した結果ではありません。
- **1 stageあたりの演算**は3Dのほうが多くなります（成分が1.5倍、場のvector回転、回転面の二次／円錐の根探索）。軸近傍を通る粒子が少ないケースでは、3Dのほうが遅くなり得ます。
- **見積り**（ケースAと同じ場・物理・h・8 worker、区間数が粒子数に比例すると仮定した線形外挿）：

| 粒子数 | 実行時間の目安 | 計画メモリ（3D・8 worker） | 結果サイズの目安（121 frame） |
|---:|---:|---:|---:|
| 10,000 | 約1〜2分 | 0.82 GB | 約0.09 GB |
| 50,000（実測） | 6.0分 | 0.98 GB | 0.44 GB |
| 100,000 | 約12分 | 1.19 GB | 約0.9 GB |
| 1,000,000 | 約2時間 | 2.51 GB | 約8.7 GB |

時間は「1,491区間／粒子 × 4.9 µs」から求めています。区間数は粒子の寿命（このケースは全粒子が5 ms以内に終端）とhで変わるため、滞在時間が長いケースや小さいhでは比例して増えます。同一hostの共有負荷下での観測で、可搬な性能保証ではありません。

## 5. 3Dでの境界条件

### 5.1 回転面と壁law

RZの境界線分（`line2`）を全周回転した面を解析的に扱います。水平線はdisk／annulus、鉛直線は円筒、斜線は円錐面になります。

| 項目 | 2D（RZ meridional） | 3D（XYZ） |
|---|---|---|
| 壁の形 | 断面の線分 | 回転面：`f(X) = n_r (hypot(x, y) − r0) + n_z (z − z0) = 0` と母線の有限範囲 |
| 法線 | (n_r, n_z) | (n_r x/r, n_r y/r, n_z)。一意でない円錐頂点などは明示failure |
| 軸 r = 0 | chartのfold（壁反射ではない） | eventなし。速度を連続に進める |
| 候補探索 | 2D box → BVH | XYZ boxの最小・最大半径からRZ boxを作り、同じBVHを再利用 |
| first hit | path上の最早hit | 同じ。3次Bernstein制御点の包含で最早候補を局在。endpointの弦だけでは判定しない |
| 接触 | 点接触と有限半径の両方 | 点接触のみ（`contact_radius_m = 0`、`particle_center`）。正の半径はcheckで拒否 |
| 周期境界 | XY並進periodicあり | なし |
| hit後 | hit状態から残時間を再実行 | 同じ。同時facetは共通のcorner policy |

| 壁law | 2D | 3D | 3Dでの意味 |
|---|:-:|:-:|---|
| `stick` / `escape` / `hold` | ○ | ○ | 終端。数値stickは物理付着の認定ではない |
| `specular` | ○ | ○ | 実法線で鏡面反射。速さと L_z を保存 |
| `restitution` | ○ | ○ | 法線係数と、二つの接線方向に同じ接線係数 |
| `probabilistic_stick` | ○ | ○ | 1回のhitで1回判定。非付着側に同motionのlawを指定 |
| `isotropic`（半円の角度一様） | ○ | × | 2D専用 |
| `isotropic_hemisphere`（立体角一様） | × | ○ | 3D専用。速さを保存し、極角と方位角を独立にdraw |
| `maxwell_thermal` | ○ | × | 2D専用。XYZへは流用しない |

### 5.2 散乱方向の分布は2Dと3Dで別物

![図5](rz_xyz_3d_extension_report_2026-12-07_figures/fig5_wall_scattering_law.png)

μを反射方向と内向き法線のcosとすると、3Dの立体角一様では p(μ) = 1（平均速度は −s n／2、各成分の二乗平均は s²／3）、2Dの角度一様では p(μ) = 2／(π√(1−μ²)) です。2Dの方が法線方向へ偏るため、同じ「等方散乱」でも壁からの戻り方が変わります。COMSOLの元モデル（`wall1`はRZ角一様で方位成分0）と3Dの `isotropic_hemisphere` は同じlawではありません。

## 6. 3D分布（粒子源）の生成

`source_builder` が入力側で一度だけrealizeし、coreは再samplingしません（[入力準備設計](../solver/docs/rz_xyz_preparation.md)）。

| 操作 | 入力 → 出力 | 使う測度・式 | 状態 |
|---|---|---|---|
| 体積分布から生成（`source-generate`） | RZの一定／P1数密度 n → XYZ internal行 | `dV = r dr dθ dz`。cellの人口 `M_c = (πA/6)[(Σn_i)(Σr_i) + Σn_i r_i]` で選び、cell内は n·r に比例 | 実装済み |
| 回転面から生成 | 一定の面放出rate → facet／parameter／方位角 | 回転面積 `πL(r0 + r1)`。facet内は r に比例する逆CDF | 実装済み |
| 方位角 | 明示した角度区間で一様 | 全周一様は自動では選ばない。sector制限と全人口の再配分を区別 | 実装済み |
| 既存行の方位展開（`source-expand`） | 一時刻の親行 → 子XYZ行 | 親子ID対応を保持し、子weightの合計＝親weight | 実装済み |
| 保存RZ軌道の回転表示 | 2D結果 → 図 | 固定θの表示コピー。新しい3D計算ではない | 実装済み |
| 直接3D（tet4／tri3）のP1密度 | tet／三角形 → XYZ行 | `M_c = (V_c/4)Σn_i`、Dirichlet重心座標 | 後続設計 |
| 時間変化する発生rate | 区分線形rate → release時刻と位置 | 時刻の逆CDFと、時刻条件付きの位置law | 後続設計 |

![図6](rz_xyz_3d_extension_report_2026-12-07_figures/fig6_source_radial_measure.png)

数密度が一定でも、3Dの体積に一様な粒子は半径分布が r に比例します。RZ断面で面積一様に置くと、内側が過密・外側が過疎になります（図は Ri = 1、Ro = 2 の解析式とnumpy標本による説明で、solverの出力ではありません）。

- 粒子数 N は利用者指定で、物理数を表すweightは `M/N`（M は積分した人口）です。数密度へさらに `2πr` を掛けたものを密度として保存しません。
- 実行確認：r = 1〜2 m、z = 0〜1 m のannulusに32粒子を生成し、総粒子数 3π をweightへ保持。32親 → 64子の方位展開でweight合計を保存しました（[実装記録](../solver/evidence/rz_xyz_2026_11_26/README.md)）。
- sourceの配列は1行あたり 108 → 124 byte（位置・速度の1列追加）です。

## 7. メッシュの内容

### 7.1 三種類のmesh

| mesh | 用途 | 内容 | 状態 |
|---|---|---|---|
| RZ計算mesh | 場の補間、support判定、hit候補 | 既存の2D volume（tri3／quad4）と境界 `line2`、P1／Q1／regular場 | 既存を再利用。3D化で変更なし |
| 回転surface mesh | 3D表示、surface export | 境界線分をθ方向にS分割した三角形。seam共有、軸はfan化、元facet／boundary／material対応を保持 | 実装済み。分割数を変えても計算のhitは不変 |
| 3D volume mesh（tet4等） | 非軸対称場、外部3D解析 | tet4 volume、tri3境界、P1tet場 | 未実装（工程C3） |

ケースA/Pの計算meshは 7,752節点、15,116三角形、境界線分320本、27 field（scalar 20、vector 7）で、場の実行時配列は 2.3 MB です。
回転surface meshは、線分1本につきS分割で三角形 2S 枚（軸上はS枚）になります。確認例は線分4本・12分割で48頂点・96三角形です。

### 7.2 もし3D volume meshへ展開した場合（概算）

![図7](rz_xyz_3d_extension_report_2026-12-07_figures/fig7_direct_3d_mesh_estimate.png)

ケースA/PのRZ meshを方位K分割で回転し、三角形1枚を3個のtet4に分けると仮定した概算です（節点 ≈ 7,752 K、tet ≈ 45,348 K、float64の場とint64の接続のみ。探索構造・軸近傍の縮退処理は含みません）。

| 方位分割 K | 節点数 | tet数 | 場 [MB] | tet接続 [MB] | 合計 [MB] | 現行比 |
|---:|---:|---:|---:|---:|---:|---:|
| 現行（RZ参照） | 7,752 | （三角形15,116） | 2.1 | 0.4 | 2.5 | 1 |
| 24 | 18.6万 | 109万 | 61 | 35 | 96 | 約39倍 |
| 72 | 55.8万 | 327万 | 183 | 104 | 288 | 約116倍 |
| 360 | 279万 | 1,633万 | 915 | 522 | 1,438 | 約580倍 |

軸対称の場であれば、3D meshへ展開しても情報は増えず、配列だけが方位分割数に比例して増えます。現行設計がRZ参照を採用している理由です。

## 8. 未対応と拡張時に追加で必要になるもの

| 拡張 | 追加で必要な配列・処理 | コストへの影響 |
|---|---|---|
| XYZの時間依存場（R3） | 既存の snapshot×節点 配列と線形時間補間をXYZ stageへ接続 | 場の配列が snapshot数倍（2Dの時間場と同じ） |
| swirl（方位流） | vectorを (A_r, A_θ, A_z) の3成分で格納、軸のregularity | vector場が1.5倍 |
| 有限半径接触 | 球と回転面・稜線・頂点の最近点、接触法線 | event workの増加（未見積り） |
| 直接3D mesh／場（C3） | tet4 locate、P1tet補間、三角形面hit、3D探索構造 | 7.2節のとおり場とmeshが2〜3桁増加 |
| 3D nativeとの確率比較 | 同じ3自由度・noise・壁lawのCOMSOL参照 | solver側のコストではなく外部計算 |

精度面の未認定事項（統計的等価性、Brownian・壁衝突後のnative対応、実験妥当性）は[実装記録](../solver/evidence/rz_xyz_2026_11_26/README.md)の「完成範囲」を参照してください。

## 9. 空間メッシュと空間分布の図

50,000粒子のケースAについて、保存済みの入力（case）と結果（final）をそのまま描画した図です。solverでの再計算はしていません。
粒子源は r = 160 mm、z = 24.5 mm にある約1 mm角のspot（方位角 θ = 0）で、チャンバーは r ≤ 250 mm、z ≤ 130 mm です。

### 9.1 計算メッシュ（RZ断面）

![図8](rz_xyz_3d_extension_report_2026-12-07_figures/fig8_rz_mesh.png)

![図9](rz_xyz_3d_extension_report_2026-12-07_figures/fig9_mesh_cell_size.png)

| 項目 | 値 |
|---|---|
| 節点／三角形（tri3） | 7,752／15,116 |
| 境界線分（line2） | 320本（壁272、流出口18、inlet／付着面30） |
| cell寸法 √(面積) | 最小 0.04 mm、中央値 0.88 mm、最大 2.80 mm |
| 細かい領域 | 下部電極の表面付近、r = 150 mm の溝、段差の角、inlet付近 |

3D計算でもこのメッシュをそのまま使います。粒子の位置 (x, y, z) から r = hypot(x, y) を求めて、この断面上で場を補間します。

### 9.2 回転surface mesh（表示・交換用）

![図10](rz_xyz_3d_extension_report_2026-12-07_figures/fig10_revolved_surface_mesh.png)

境界線分を方位24分割で回転した三角形meshで、7,658頂点・15,312三角形です。弦による半径方向の最大ずれは 2.14 mm です。
図は方位の区切りと断面の角を通る輪だけを線で描いています。分割数は表示の粗さを決めるだけで、計算のhitは解析的な回転面で判定します。

### 9.3 背景場の空間分布

![図11](rz_xyz_3d_extension_report_2026-12-07_figures/fig11_field_distribution.png)

電場は電極・壁の近く（sheath）に集中し、bulkでは1 V/m未満です。電子密度はbulkでほぼ一様（約10¹⁵ 1/m³）、壁際で低下します。
粒子源は下部電極のsheath内にあります。27 fieldすべてがこの断面の節点値で、3Dでも同じ配列を参照します。

### 9.4 粒子の停止位置：2Dと3Dの比較

![図12](rz_xyz_3d_extension_report_2026-12-07_figures/fig12_stop_positions_rz.png)

![図13](rz_xyz_3d_extension_report_2026-12-07_figures/fig13_stop_positions_xy.png)

![図14](rz_xyz_3d_extension_report_2026-12-07_figures/fig14_stop_radius_2d_vs_3d.png)

| 項目 | 2D（RZ） | 3D（XYZ） |
|---|---:|---:|
| 停止粒子数（50,000中） | 44,086 | 43,055 |
| 停止位置の半径の中央値 | 160.3 mm | 164.4 mm |
| 方位角 ±30度以内で停止 | （方位なし） | 70.4% |
| 方位角 ±90度以内で停止 | （方位なし） | 90.9% |

- RZ断面で見ると、2Dと3Dの停止位置はどちらも粒子源の近くと外周に集中し、大局的な傾向は近いです（図12）。
- 3Dでは方位方向の広がりが得られます。約7割が粒子源から±30度以内に停止し、残りはチャンバー全周へ広がります（図13）。2Dの結果を回転表示しても、この分布は得られません。
- 半径分布は中心軸の近くで大きく異なります（図14）。2Dは r < 50 mm でほぼ一定の停止数ですが、3Dは軸に近いほど少なくなります。3Dでは同じ幅の半径binの面積が r に比例して小さくなるためと整合しますが、原因を分離した実験ではありません。
- 図13の上面図は全z・全面の射影で、一枚の平面（例えばウェハ面）への付着密度ではありません。数値stickは物理的な付着の認定ではありません。

