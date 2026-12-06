# ケースA/P：スポット源50,000粒子の3D・2D輸送比較

2026-11-26。ケースA・Pの静的な軸対称RZ背景場と回転形状を使い、各50,000粒子の3D輸送と、同じ初期粒子を射影した2D輸送を新たに計算した。本計算4件はすべて8 CPU worker、0–30 ms、failure 0で完了した。3Dの停止割合はA 86.110%、P 86.538%で、2Dよりそれぞれ2.062、1.904 percentage points（pp）低かった。初回境界到達の代表時間は近いが、停止先には約5 ppの差があり、局所スポットの方位分布も2Dでは表せない。

今回の3DはRZ場をCartesian基底へ変換し、実際の状態 `(x,y,z,vx,vy,vz,Z)` を積分する計算である。表示のために2D軌道を全周へ複製したものではない。円柱座標のr・方位角・vr・vthetaはXYZ結果から求める。場と形状は軸対称だが、局所sourceや粒子分布へ軸対称性を強制しない。

計算開始前の採用条件は[plan.json](plan.json)に保持する。本記録が今回の結果・解釈・再開先を所有し、[前段の実装・287粒子評価](../rz_xyz_2026_11_26/README.md)とは母集団を区別する。新規artifactの基準はsolver内の `.artifacts/spot_ap_50000_20261126/`。COMSOLの場・モデル来歴を再利用しているが、新しい50,000粒子のnative COMSOL計算は行っていない。

## 1. 同じ問題として固定した入力

スポット位置・径の指定がなかったため、共通放出域の中心 `XYZ=(160,0,24.5) mm`、直径1 mmの一様体積球を仮定した。中心・初期速度の参照は既存初期粒子の `particle_id=144` で、source group番号ではない。最寄り材料境界から中心は2.5 mm、球全体でも最低2.0 mm離れる。この仮定を変える場合は別sourceとして再計算する必要がある。固定plan・producerの来歴文字列「source ID144」はこの初期粒子を指す。

| 入力 | 今回の条件 |
|---|---|
| 計算粒子 | A/P・2D/3Dで共通の50,000 ID、重み1、全放出時刻0 s |
| 初期位置 | 一度だけ生成した一様XYZ球。source用PCG64 seed=20261126 |
| 2Dの初期位置 | 同じXYZ行を(r,z)へ射影。独立な一様RZ円盤・全周ringへ置換しない |
| 初期円柱速度 | (vr,vtheta,vz)=(-0.003877750626,0,0.02429643475) m/s。位置の方位でXYZへ変換 |
| 電荷・物性 | 初期Z=-1、以後動的帯電。質量1.1519173063162575e-21 kg |
| 粒径・体積・接触 | drag直径10 nm、電気半径5 nm、排除体積5.235987755982989e-25 m³、point contact |
| 背景場 | 各A/Pの既存canonical入力。7,752節点・15,116三角形、27 field |
| 作用 | drag、Brownian、electric、ion drag、lift、thermophoresis、DEP、gravity/buoyancy、連続Z |
| 壁 | 停止確率0.5。非停止時は2Dが内向き半円角一様、3Dが内向き半球立体角一様 |
| runtime乱数 | seed=31。source生成と分離し、次元間でBrownian軌道の同一性を要求しない |

全50,000粒子のgeometry・必須field supportと有限性を確認した。CSVとcanonical XYZ位置・速度・IDはbitwise一致、対応profileの正規化RZ初期state hashも一致する。同じIDはBrownian実現や境界到達順が同じという意味ではない。scalar friction、成分当たりのforce diffusion D、質量等を保持し、3Dの総速さを2Dへ近づけるnoise調整はしていない。

[独立した入力readback](../../.artifacts/spot_ap_50000_20261126/main_source_field_retention_review.json)では、本計算4入力のgeometry、全27 field、layoutが対応する元A/P入力と配列content hashで一致し、完了runも登録YAMLとcanonical論理identityへ結び付くことを確認した。これは来歴の保持の検査で、場の精度そのものの認定ではない。

Dは既存native RK4 white-limit対応の5/9を含む明示companionを継承した。3D native Brownian covarianceを新たに認定した値ではない。原MPH・保存native・過去の実行物は変更していない。

## 2. 全母集団の結果

本計算はh=0.5 us、60,000 macro steps、共通121保存時刻、Brownian base depth=2、adaptive max depth=5。nominal base leafは125 ns、最深leafは15.625 nsで、壁後の短い残時間rootはこの限りでない。各計算を公開CLIから8 processで実行した。20 CPU core、RAM 63.6 GiBのhostで、数値計算の同時実行は最大2件に制限した。

| case | 運動 | 停止数（全放出割合） | 流出数（同） | failure | CLI実時間 |
|---|---|---:|---:|---:|---:|
| A | 2D RZ | 44,086（88.172%） | 5,914（11.828%） | 0 | 771.294 s |
| A | 3D XYZ | 43,055（86.110%） | 6,945（13.890%） | 0 | 362.996 s |
| P | 2D RZ | 44,221（88.442%） | 5,779（11.558%） | 0 | 796.689 s |
| P | 3D XYZ | 43,269（86.538%） | 6,731（13.462%） | 0 | 369.533 s |

最終active・pending・heldも全caseで0、release ledgerは各50,000行。4件すべて公開 `inspect --verify` と `analyze` を実行した。停止座標はterminal event点と完全に一致し、必要な終端時刻・初回hit・保存active行の欠損はなかった。ここで停止は数値terminalであり、実物のadhesion、濃度、付着fluxの認定ではない。

| 観測量 | A：2D → 3D | P：2D → 3D |
|---|---:|---:|
| 停止割合差（3D−2D） | −2.062 pp | −1.904 pp |
| 同・粒子差の近似SE | 0.194 pp | 0.192 pp |
| 同・近似95%区間 | [−2.442,−1.682] pp | [−2.280,−1.528] pp |
| 初回境界到達時刻中央値 | 70.005 → 69.749 us | 65.757 → 65.543 us |
| 停止時刻中央値（各自の停止群） | 148.227 → 140.940 us | 144.808 → 138.319 us |
| 制限平均active時間 | 203.794 → 185.437 us | 202.060 → 183.818 us |
| 同・3D−2D差 | −18.358 us（SE 0.817） | −18.242 us（SE 0.823） |
| active割合の保存clock上の最大差 | 3.900 pp（340 us） | 3.856 pp（330 us） |
| 初回hit CDFの保存clock上の最大差 | 1.832 pp | 1.742 pp |

全放出数50,000を分母とする。初回hitはoutlet到達を含み、axis foldは含まない。制限平均active時間はrelease/terminal ledgerから各粒子のactive期間を30 msで制限して平均した値で、保存frameの台形積分ではない。全粒子が終端へ達した今回では打切り粒子はない。

SEと近似区間は同一IDのindicator・lifetime差から求めた一つのseed、固定sourceでの粒子stream精度である。反復hitや121 frameを独立標本としていない。数値bias、複数seedの不確かさ、同時信頼区間や正式なequivalenceを表さない。量の定義と全数値は[comparison.json](../../.artifacts/spot_ap_50000_20261126/comparison_final/comparison.json)に保存した。

## 3. 空間分布・方位運動と差の原因

[時間変化とCDF](../../.artifacts/spot_ap_50000_20261126/comparison_final/population_outcomes.png)、[AのRZ分布](../../.artifacts/spot_ap_50000_20261126/comparison_final/caseA_rz_active_panels.png)、[PのRZ分布](../../.artifacts/spot_ap_50000_20261126/comparison_final/caseP_rz_active_panels.png)、[停止分布のRZ射影](../../.artifacts/spot_ap_50000_20261126/comparison_final/terminal_capture_rz.png)、[スポットと3D停止点のXY射影](../../.artifacts/spot_ap_50000_20261126/comparison_final/xyz_spot_capture_xy.png)を作成した。同じbins・軸・時刻を使い、後期の少数survivorの条件付き分布を全人口の差と混同しない。XY停止図は複数z・複数surfaceの射影で、一枚の平面への付着密度ではない。

全停止率の差が約2 ppでも、停止先の差はそれより大きい。以下のIDは今回のgeometryに束縛した番号で、材料名を推定して付けていない。

| 停止先または流出先 | A：2D → 3D | P：2D → 3D | 差（A / P） |
|---|---:|---:|---:|
| 境界6（r=0–150、z=20.5–22 mm）停止 | 14.184 → 9.114% | 14.320 → 9.298% | −5.070 / −5.022 pp |
| 境界8（z=130 mm）停止 | 24.090 → 19.606% | 23.996 → 19.452% | −4.484 / −4.544 pp |
| 境界33停止 | 29.258 → 29.488% | 29.670 → 29.926% | +0.230 / +0.256 pp |
| 境界37（r=240、z=108–123 mm）停止 | 3.424 → 4.944% | 3.336 → 4.756% | +1.520 / +1.420 pp |
| 境界41（r=250、z=0–100 mm）停止 | 11.594 → 16.576% | 11.514 → 16.660% | +4.982 / +5.146 pp |
| outlet境界35流出 | 11.828 → 13.890% | 11.558 → 13.462% | +2.062 / +1.904 pp |

確認できた次元固有の違いは方位運動と壁応答である。初期方位の円周標準偏差0.0802°に対し、100 usの3D active群はA 15.115°、P 15.085°へ広がった。同時刻のvthetaの10/50/90%点はAで約−970/−3/984 m/s、Pで−974/0/986 m/s。最終停止群の円周標準偏差はA 42.657°、P 42.686°、wrapped方位の10–90%点はおおむね−47°～+47°だった。各時刻のsurvivor、または停止群に条件付けた値なので、同一群の時間成長率ではない。全周一様分布でもなく、2D断面を全周へ複製すると局所sourceの情報を失う。

慣性運動を円柱座標で表すと、3Dのdvr/dtにはvtheta²/rが現れる。無swirl背景でもBrownian・半球反射が方位速度を生成するため、vtheta=0を常に強制する2Dとは運動が異なる。初回hitのCDFにも差があるので、差の全てを反射後のwall lawだけに帰すことはできない。

一つのfacetに当たって非停止だった反射を用い、mu=−(v_post dot outward_normal)/|v_pre|をevent ledgerから測った。角度分布から独立に求めた期待値は、2DでE[mu]=2/pi=0.636620、3Dで1/2、二乗平均はそれぞれ1/2、1/3である。

| case・運動 | 対象反射数 | mu平均 | 期待mu平均 |
|---|---:|---:|---:|
| A・2D | 41,958 | 0.636363 | 0.636620 |
| A・3D | 40,334 | 0.501245 | 0.500000 |
| P・2D | 42,100 | 0.636471 | 0.636620 |
| P・3D | 40,582 | 0.501136 | 0.500000 |

muの粒子cluster近似SEは約0.0014–0.0015。全対象反射で速さ保存比は1、最大絶対差は6.7e-16以下、無効normal・複数facet除外は今回0だった。意図した散乱分布の違いが実計算にも現れている。これは再接触・停止先を変える機構として支持されるが、Brownian次元、円柱運動、wall lawの寄与率はablationで分離していない。

## 4. 数値解像度と決定論的対応の確認

共通source先頭2,048行、0–5 msで、A/P・2D/3Dのh=1/0.5/0.25 usと、3Dのh=0.25 usにおけるbase depth=2/3/4を実行した。adaptive maxは全て5、runtime seedは31、場・物性・壁・sourceは固定した。h比較ではbase depth一定なので、hを半分にすると絶対leaf幅も半分になる。これは係数凍結だけの誤差分離ではなく、同じ相対path方針でのh refinement感度である。最小hでのdepth比較を別に行った。

各256行、0–10 us、h=0.5 usではnoiseを除去した対応controlを実行した。directory名のno_noise_specularは非停止branchのみをspecularへ変更した意味で、停止確率0.5は残る。planを後から書き換えず、全boundary event=0・全256行active/finiteの窓だけを決定論的pre-event縮約の確認に使う。壁後の対応を認定するcontrolではない。

登録したpilot 16件・control 4件をすべて8 workerで完了し、各入力identity・結果content・全粒子coverage・実macro数・モデル・clock・failure 0を確認した。本計算4件を合わせた全24件の集計は[resolution_final.json](../../.artifacts/spot_ap_50000_20261126/resolution_final.json)。本計算も全粒子が保存5 ms時点までに終端へ達しているので、今回の実現での5 ms event-ledger終端集計は30 ms集計と一致する。

無noise controlはA/Pとも全12保存時刻で256/256 active、全boundary event=0だった。10 usの3D射影−2D差は次の通りで、この限定条件では座標・力・帯電の接続が丸め誤差程度で対応した。

| case | RZ位置RMS差 [m] | RZ速度RMS差 [m/s] | 電荷数RMS差 [e] |
|---|---:|---:|---:|
| A | 8.646e-17 | 5.333e-14 | 2.571e-15 |
| P | 8.514e-17 | 4.242e-14 | 2.105e-16 |

Brownianありの停止数は以下。分母は各2,048で、本計算50,000とは分ける。h変更間で同一Brownian pathを主張しないため、有限標本ばらつきと離散化感度の両方を含む。

| case・運動 | h=1 us | h=0.5 us | h=0.25 us |
|---|---:|---:|---:|
| A・2D | 1,799 | 1,825 | 1,817 |
| A・3D | 1,738 | 1,732 | 1,731 |
| P・2D | 1,810 | 1,820 | 1,824 |
| P・3D | 1,756 | 1,757 | 1,742 |

3D単独のh=0.5→0.25 usによる停止割合変化はA −0.0488 pp、P −0.7324 pp、近似SEはそれぞれ0.943、0.941 ppだった。隣接h間の最大停止割合差は2DでA 1.270/P 0.488 pp、3DでA 0.293/P 0.732 pp。制限平均active時間の隣接h間最大差は2DでA 3.525/P 1.080 us、3DでA 1.047/P 1.511 usである。

[同じhのmain/pilot最終state照合](../../.artifacts/spot_ap_50000_20261126/prefix_final_state_identity.json)では、全4組の先頭2,048 IDの最終lifecycle・位置・速度・電荷がbitwiseで一致した。これは粒子数・slabが異なる今回の最終stateのidentity確認であり、全event ledger・全保存frame・連続pathの一致を検査したとは言わない。小集団と全母集団で停止割合が違うことを、そのまま粒子数依存の数値不具合とは解釈しない。

2Dと3Dの差そのものがh変更でどれだけ動くかも確認した。次表の右二列は、2,048粒子で求めた「3D−2D差」のh=0.5→0.25 usによる変化で、本計算の誤差上界ではない。

| 指標 | 本計算の3D−2D差 A / P | pilotでの次元差の変化 A / P |
|---|---:|---:|
| 全停止割合 [pp] | −2.062 / −1.904 | +0.342 / −0.928 |
| 境界6停止割合 [pp] | −5.070 / −5.022 | +1.270 / +0.879 |
| 境界8停止割合 [pp] | −4.484 / −4.544 | −1.270 / −1.855 |
| 境界41停止割合 [pp] | +4.982 / +5.146 | +2.393 / +1.807 |
| 制限平均active時間 [us] | −18.358 / −18.242 | +4.367 / +0.047 |

停止先の移動・active時間短縮は、各mode単独の隣接h変化より大きく観測された。ただしPの全停止差や境界41の次元差にも無視できない変動があるため、約2 pp・約5 ppという効果量を厳密な収束値とは認定しない。捕集CDFの本計算差約2.42 ppはpilotのh変化最大A 3.125/P 2.832 ppと同程度で、初回hit CDF差約1.8 ppもpilot最大約1.9 ppと同程度だった。初回hit中央値の0.2–0.3 us差や停止中央値の約6–7 us差も、微差まで数値的に分離できたとは言えない。

h=0.25 usでbase depthを2→3→4へ増やした場合、A/Pとも停止・流出・境界別個数と保存clock上の4種類のCDF/active割合は変わらなかった。制限平均active時間の隣接depth変化最大はA 0.0002244 us、P 0.00000660 usで、完全なpath/time一致ではない。壁候補には条件付きmax depth=5も用いるため、この小さな感度を連続OUのexact first-passageや一般的なzero errorへ拡張しない。

結論は、共通場・源で3Dの方位運動と停止先再配分を観測し、独立controlと数値感度を確認できたという範囲である。2,048行・一seedのh/path感度から全50,000の絶対誤差、収束次数、正式な等価性は認定しない。方位分布の精密な収束や背景mesh精度も別の評価である。

実source点の緩和時間は229.7–232.1 us、h/tauは約0.00215–0.00218。h=0.5 usの凍結joint OUの一成分位置増分noise標準偏差は約15.9–16.2 umである。これは独立な係数式からの目安で、hit・場補間精度の証明ではない。保持したD/dragの凍結定常速度一成分sigmaは約837–856 m/sを含意するが、実測平衡・通常FDT・実機速度の認定ではない。[scales.json](../../.artifacts/spot_ap_50000_20261126/scales.json)に入力範囲と式を残した。

## 5. 計算時間・容量

本計算の実行manifestに保存されたowned-memory計画は2D 946,394,008 byte、3D 984,887,168 byteで、4096 MBの指定予算内。入力出版時のprepare計画はそれぞれ945,396,558 / 983,915,514 byteであり、上記は実行時の値を記載した。いずれもsolver所有配列の予測peakで、OS・process RSSのhard capではない。CLI時間は起動・cache/read・writerを含み、最大2件の数値計算と通常の後処理が重なった。同一方程式の1/8 worker scaling試験や、分離したbenchmarkではない。

今回3Dが短時間だったことだけから、3D一般が2Dより高速とは言えない。2DにはA/Pで8,534/8,566回のaxis foldと約312万回のevent refinementがあり、3Dはaxis foldなし、refinement約27.4万回。accepted particle piecesもAで2D 8,334万、3D 7,453万と異なる。仕事量の差は確認できるが、全時間差をprofilerで原因分離していない。event refinement最大depth 38等はgeometry/proposalの検査深さであり、Brownian depth 2/5とは別の値である。[performance_main.json](../../.artifacts/spot_ap_50000_20261126/performance_main.json)へ実測を保存した。

## 6. 結果の利用・再実行・監査

[比較図と集計](../../.artifacts/spot_ap_50000_20261126/comparison_final/index.html)、[Aの3Dビュー](../../.artifacts/spot_ap_50000_20261126/views/caseA_xyz/index.html)、[Pの3Dビュー](../../.artifacts/spot_ap_50000_20261126/views/caseP_xyz/index.html)を生成した。final表示は全停止点、event点表示は10,000点上限だが集計は全eventを使う。実際の比較PNGを目視確認した。50,000粒子版のinteractive browser操作確認は未実施。保存frame間に存在しない軌道やnative反射履歴を補っていない。

ビューの回転surfaceは24方位sectorの表示meshであり、collision計算の解像度を表さない。今回の表示meshの最大弦偏差は約2.14 mmで、輸送計算は元RZ境界の回転面を用いる。

入力生成は[prepare_cases.py](prepare_cases.py)、全母集団集計は[analyze_comparison.py](analyze_comparison.py)、数値感度集計は[analyze_resolution.py](analyze_resolution.py)を使用する。solverディレクトリのPowerShellから、例えば出版済み入力を新規出力先へ実行する。

```powershell
uv run --locked chamber-particles check .artifacts/spot_ap_50000_20261126/cases/caseA/main/xyz/h0p5us_d2/case.yaml --workers 8
uv run --locked chamber-particles run .artifacts/spot_ap_50000_20261126/cases/caseA/main/xyz/h0p5us_d2/case.yaml -o .artifacts/spot_ap_review_new/A_xyz --workers 8
uv run --locked chamber-particles inspect .artifacts/spot_ap_review_new/A_xyz --verify --json
uv run --locked chamber-particles analyze .artifacts/spot_ap_review_new/A_xyz -o .artifacts/spot_ap_review_new/A_summary.json
```

実行したexact commandはartifactのmain run・pilot receiptに保存した。上例の新規出力先は未実行で、既存結果へ上書きしない。memory予算は出版済みYAMLに保持し、CLI引数では指定しない。inventory.jsonに24入力のpath・hash・h/depth・prepare結果が入る。上記CLI optionは実際のhelpと照合した。

| 対象 | SHA-256 |
|---|---|
| 事前plan | 7957d9db667a8225149fba5d80bd01c80478e3ea3e6941ae1968f771e69b584b |
| 入力inventory | c2dc5295b8dd26e3e737d19c7f55c6146735cbbd994307fa5ddc6244d19ec4e3 |
| 実現XYZ source CSV | 8f82ee887db18d6adc6f3dc1433c0ba66859743aadea3d2c1a32f831834817c8 |
| 正規化RZ初期state | e98941b5443c9d15f3f4ae0e14484f0c3468ca1269a57393a851668f9a82aac5 |

ファイルSHA、canonical論理content hash、正規化state hashは別物。全データは本workspaceの監査用artifactで、Git cloneだけで取得できるbundleではない。production sourceとlockは固定し、結果を合わせるmodel・係数・許容値変更はしていない。

[最終確認記録](final_verification.json)へ全24結果のmanifest・入力identity・worker・coverageとartifact hashを束縛した。production Pythonとproject/lock計77ファイルは計算前・後・最終確認時でbyteとfile集合が一致する。入力・局所式、集計式、実数値、本文を分担とは別の担当が照合し、prepare/実行memory値の区別、particle_id=144の意味、無noise controlのpre-event範囲を修正・確認した。最終数値節にも必須指摘は残っていない。今回のevidence PythonのRuffとformat確認、本文の全local参照照合を実行した。production変更はなく、本体の全test suiteを新たに実行したとはしていない。

## 7. 評価できる範囲

今回の同じsource・場・物性では、2Dと3Dの大局的輸送時間・停止傾向は近い。一方、約2 ppの停止率差、約5 ppの個別停止先差、実際の方位広がりが残る。2DはRZ全体の傾向を見る比較対象になるが、局所スポットの方位別停止位置や数ppの停止先精度を要求する用途へ同等と見なす根拠はない。要求budgetがないため、観測結果から許容値を作って一括PASSとは判定しない。

背景mesh・P1転送/recovery・独立field精度、3D nativeの同一Brownian/wall model、複数runtime seedのensemble、物理source rate・実adhesion・実験比較は今回の新規評価に含まない。それらを認定する場合は対象observableと精度budgetを先に定める。この制限は、今回実行した比較と追加資格の境界である。

## 8. cloneへ同梱した結果・図（2026-12-07追加）

`.artifacts/spot_ap_50000_20261126/`はGit除外のままである。主要な集計と図だけを[results/](results/)へbyteコピーした。
入力case、全result、`display_data.npz`と`web_points.json`は同梱していない。数値・図は再計算しておらず、上記の評価範囲も変えていない。

- [比較図と集計](results/comparison_final/index.html)、[comparison.json](results/comparison_final/comparison.json)
- [軌道図（XYZ 64本、RZ 64本・全50,000）](results/trajectory_graphs_final/index.html)
- [3D表示の入口](results/animation_3d_20261127/index.html)、[全粒子animation](results/animation_3d_20261127/all_particles_animation.html)、[2,000軌道](results/animation_3d_20261127/trajectories_2000.html)、[GIF](results/animation_3d_20261127/companions/all50000_particles_no_lines.gif)
- [Aの3Dビュー](results/views/caseA_xyz/index.html)、[Pの3Dビュー](results/views/caseP_xyz/index.html)
- [解像度集計](results/resolution_final.json)、[性能](results/performance_main.json)、[scale](results/scales.json)、[最終state照合](results/prefix_final_state_identity.json)、[入力readback](results/main_source_field_retention_review.json)
