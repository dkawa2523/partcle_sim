# 静的軸対称RZ場とXYZ粒子運動の実装・引渡し

## 目標と現在位置

2026-11-26着手。branchは`feature/rz-xyz-static-20261126`、基点HEADは
`d8d8bbf9c02939d6e283fe016244bf4b2c16e342`と開始時点の未コミット変更です。
既存の作業を保持してbranchを作成しました。本記録をこの目標の引渡し先とします。

利用者が自分のRZ形状・静的背景場から、XYZ粒子源の準備、機能選択、check/run/resume、
XYZ/RZ/方位・時刻別結果の解釈と再利用まで実行できることが目標です。
決定論的R1だけへ縮めず、採用したR2の必要物理、分布生成、結果集計、配布まで完了させます。
評価の基点は現在のCOMSOL **ケースA・ケースP**です。Vigusの結果・設定を新しい既定値や3D参照へ流用しません。

## 変更する事実と担当

- motionは`axisymmetric_rz_xyz`、state basisは`cartesian_xyz`、query/geometryはRZ。
  XYZの軸通過にはmeridional foldを適用しません。
- coordinates/dynamics/physicsがRZ入力packからXYZ stage packと同stageの力・帯電・証明を所有します。
- geometry/events/boundariesが回転面候補・最早hit・XYZ法線と応答を所有します。
- source/canonical/outputが基底・surface方位・三成分の保存と結果contextを所有します。
- integrators/stochastic/cpu/transport/engineは同じ数値path、accepted prefix、残時間、並列・観測・復旧を三成分へ接続します。
- 通常clientのsource生成、analysis/export/view、編集可能例題と外部A/P評価を公開経路へ接続します。

canonicalは4、resultは6、checkpointは3へ更新しました。旧readerの並存はせず、現在利用する生成入力・callerを更新します。
native観測・独立参照・過去receiptのbytesは書き換えません。

## 確認した範囲と現在位置

静的no-swirl・点接触のXYZ profileは、source準備からinstalled実行・結果再利用まで実装しています。
最終ソースを固定した全体回帰・配布・公開利用と、A/Pの80run感度評価を完了しました。
ここでの完成は静的profileの機能と利用経路です。統計的等価性、native parity、実験妥当性の認定とは区別します。
設計段階の文書testや担当別の成功だけを、基盤全体の完了・科学認定へ読み替えません。

| 経路・性質 | 実行済みの根拠 |
|---|---|
| 三成分state/stage/path | 解析endpoint・連成振動子・6×6 OU共分散、条件付きsplit、公開4,096粒子oracle |
| 回転面と壁 | 非零方位速度、軸通過、plane/cylinder/cone、反射後残時間、半球角度law、corner/失敗、surfaceの時刻0departure |
| 永続化と実行資源 | 決定論的/Brownianのworkers 2→中断→workers 1再開、全科学payload、D2/D3の実配列容量 |
| sourceとconsumer | 体積/面積sampling、方位展開の親子ID/weight、実測度の密度集計、case不在のanalysis/export/view、保存RZの表示コピー |
| 自前入力と配布 | clean wheel・空cwdで全7例題、自前CSV、32/64粒子生成/展開、console/module、serial/process |
| 代表性能 | 既存P14/B03/P14-Uの小型確認とXYZ 512/4,096粒子のcold/warm・worker測定。全scale認定ではない |
| A/P | 全287粒子・30 ms、別の無noise3DOF native companion、独立した刻み・場転送診断。確率感度は80runで別評価済み |

独立レビューで検出したsurface departureの引継ぎ、source contact radiusのprepare/run不整合、
三成分OU tree/pending copyの欠落、capture windowのterminal時刻誤用、最終点表示の誤読を修正しました。
対応する公開/独立式の確認を追加または更新し、旧形式reader、第二engine、隠れたfallbackは残していません。
利用者レビューは[user_review.md](user_review.md)、配布・実装者/物理レビューは
[distribution_review.md](distribution_review.md)、実行済みsource/consumerは
[source_consumer_verification.json](source_consumer_verification.json)へ束縛します。

### A/Pの基点

直近のA/P比較は `.artifacts/case_ap_vigus_repair_20261122/native/extraction_record.md` とraw receipts、
各caseの`refined1/transport_rk4_white_limit/`を参照しています。過去directory/feature名にVigusの文字が残りますが、
この記録のnativeはA/P各287粒子・10 nmの保存caseです。新しいcaseはA/Pとして同定し、Vigus43220粒子とは混ぜません。
既存保存解は二自由度で方位速度0です。三自由度referenceとするには別のnative条件・実行証拠が必要です。
MPHと保存exportの現在hashを以下の範囲で照合しました。新しいcanonical4入力の出版、既存RZとXYZの全287粒子・30 ms計算を実施しました。
追加した無noise・非零方位速度のnative3DOF対応問題も実行し、以下では刻み感度、壁接触の有無、初期導関数と場転送を分けて評価しています。

### A/P nativeの再利用監査（読取りのみ）

`native/source_snapshot_after_companions.json`の明示した絶対pathを現在のdiskでchunk読取りし、前後size/mtimeも確認しました。
元MPHのsave、background solve、粒子solve、関数refresh/import、保存receiptの変更は行っていません。

| case | 現在MPH size [byte] | 現在SHA-256と保存snapshotの照合 |
|---|---:|---|
| A | 661,689,605 | `347061d82453944a64076644c8c83d8e88165b066f3c2470e49a408fd40a4b8c` 一致 |
| P | 661,189,185 | `fc16c9eeee0a4b244d2e01d631cea7df928e51d33b29e77a6f511254f930491d` 一致 |

`native/extraction_manifest.json`の117 artifactは全て現存し、各SHA-256が一致しました。
監査したmanifest自体のSHA-256は`382c740ad6e79e124571cb2231edba6cdb21e0a93df878e22bb1c455a2ef8c69`、
`model_inventory.json`は`1fbe11589895adfaa8387aaef407b52d317068f2cb06380e46ceb03432bbc991`です。
これは保存されたnative観測の再利用根拠であり、未取得のhistorical外部function payloadや過去assembled RHSを認定するものではありません。

Aは`comp1/fptas`、Pは`comp1/fpt`、共に`partVigusLaw -> sol37`、domain3、native長さcmです。
typed inventoryの選択physicsは両方`Formulation=NewtonianFirstOrder`、`IncludeOutOfPlane=0`、
`ReuseParticleDegreesOfFreedom=NoneParticle`、`EnableMacroparticles=0`です。保存粒子は各287 ID、121時刻、0〜30 ms、観測vphiは全て0です。
Aの静的field ownerは`sol26 last`（thermalは`sol2/Vrf=100 V`）、Pは`sol2 last`と観測式が参照する保存`sol3`です。
これらの二自由度保存解と、Brownianだけを除いた既存0〜10 us companionは3DOF referenceにはしません。
この監査時には同A/Pの3DOF companionはありませんでした。後述の新規実行は元MPHのcopy上でout-of-plane DOFを有効にし、別directoryへ保存した実行記録です。

新規native companionではout-of-plane DOFを明示し、実際の設定と方位位置・速度をreadbackしました。
[COMSOL 6.4 FPTの公式説明](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_fluid_flow.08.02.html)は
[out-of-plane DOFとfirst-order formulation](https://doc.comsol.com/6.4/doc/com.comsol.help.particle/particle_ug_acdc.07.02.html)を参照しており、
軸対称meshを使った3DOF経路は仕様上可能です。実行には現在のCOMSOL 6.4.0.429の
`COMSOL64/Multiphysics_copy1/bin/win64/comsolbatch.exe`を用い、粒子sequenceの成功と元MPHの前後hash一致を確認しました。
仕様書の記載と、実行・保存した3DOF状態の根拠は区別します。

**wall1の現式にも変更仕様が必要です。** 両caseの`wall1.vprim`はRZ角一様反射の3列で、方位成分は明示`"0"`です。
`IncludeOutOfPlane`だけを有効にしても、今回の3D立体角一様`isotropic_hemisphere`と同じlawにはなりません。
比較はまず無noise・pre-eventの3DOF companionで結線を確認し、full populationには確率0.5と3D散乱式を明示した
common-model companionを別途定義する必要があります。元A/Pの再現と、変更した3D用途の比較を区別します。

### A/P canonical4の再生成へ渡せる入力

両caseのnative旧node1,987行とrefined midpoint5,765行は、各normalized CSVがreceiptのSHA-256に一致しました。
`case{A,P}/refined1/combined_native_nodes.csv`と`adapter_fields.csv`は7,752 node、後者は43列で全値finiteです。
`point_id`は`mesh_csv/vertices.csv`の`vertex_id`と完全対応し、RZ座標差最大`8.326672684688674e-17 m`は
既存receiptの`7.105427357601002e-15 m` budget内でした。17 field mapping、domain3、元boundary/group、軸除外ID5を再利用できます。
新しいfield samplingやnative FE再solveをこの再生成の前提にする必要はありません。

旧`prepare_native_case.py`/`prepare_refined_case.py`は削除済み`tools.comsol_adapter`とcanonical3を読む履歴scriptであり、そのまま再実行しません。
現在のCSV mapping5へ`provider: comsol`とfield別の静的`snapshots: [{time_s: null, values_path: ...}]`を明示し、
現在の`chamber_particles_tools.csv_import`からcanonical4 bundleを新規出版できます。
sourceはhash固定の`native/case{A,P}_particles_initial.csv`から同じID/release/x/v/Z/m等を生成し、
XYZ化する場合のtheta/vthetaは観測済みの値と新規仮定を区別して明示します。
現行`tools.vv.comsol.prepare_vigus_transport.prepare_transport`へ新primitive caseと既存のbound format2 parametersを渡して
friction/noise/charge/ion/liftを再生成する経路が使えます。旧HDF5 readerや互換aliasは不要です。
`fixed_rk4_white_limit`の5/9 D対応は既存2D native診断のwhite-limit近似であり、3D full-case parityへ自動昇格しません。

### 現行A/P入力と実行

`prepare_ap.py`はverified raw CSVから現在のCSV mapping5、canonical4、既存の係数producerへ接続します。
`.artifacts/rz_xyz_goal_2026_11_26/ap/current/case{A,P}/`に`baseline_rz`と`companion_xyz`、checkと対応条件を保存しました。
両case・両motionで全287粒子、30 ms、30,000 macro、121 frame、failure 0を確認しました。
RZはA stuck242/escaped45、P stuck252/escaped35。XYZはA stuck251/escaped36、P stuck251/escaped36です。
XYZは三成分Dと半球散乱の明示companionであり、元native二自由度の同じ問題ではありません。
RZ保存nativeとの記述比較は各`baseline_comparison.json`、XYZの数値感度は後述の別実験です。

native3DOFの無noise対応問題は元MPHの`loadCopy`、287 realized rows、vtheta0=1 m/s、theta0=0、0–10 usです。
Brownianだけを無効にし、他のforce・帯電・wall定義と背景保存解を保持しました。COMSOLの実際のreadbackとexportは
[native_companion.py](native_companion.py)から`.artifacts/rz_xyz_goal_2026_11_26/native_xyz/`へ保存しています。
RK4は状態依存mass matrix、BDFはparticle tracing非対応で拒否されました。成功した計算はgeneralized-alpha、
manual step 1/0.5/0.25 us、rhoinf=1、rtol=1e-7です。失敗のreceiptも保持しています。
元MPHは変更せず、背景を解き直していません。nativeの初期r/z/vr/vz/Z/release/物性は原sourceに一致します。
nativeのqphi・vphiとCartesian aliasを実際にexportし、XYZ位置・速度を推測せず照合しました。

fine 0.25 usで観測済みのwall counter `NwallA` / `NwallP`をexportするcopy計算も実行しました。
初期値0、時間微分0、wall1で`Nwall+1`、非停止以外のbranchとoutlet側がterminalとなる設定をtyped readbackへ結び付けています。
全3,157行のcounterは0、全statusはactive、既存fine exportの23列はcounter追加前後でbitwise一致しました。
従ってこのfine nativeの窓ではmaterial wallへのinteractionがなく、両solverの散乱lawの違いは作用していません。
軸通過をmaterial wallには数えません。粗いnative 1/0.5 usではcounterを取得しておらず、途中の接触履歴まで推定しません。
counterの根拠は`native_xyz/native_hit_evidence.json`と各実行receipt・server logです。

候補は指数midpointの1/0.5/0.25 usを実行し、全287×11共通時刻でactive/finite、event/failure 0でした。
`prepare_ap_pre_event.py --native-times`でnativeの実float64 clockを入力へ固定し、時刻補間・時刻差の許容・回転fitは行っていません。
native終端の`9.999999999999999e-6 s`に対し、候補にはrun-end `1e-5 s`が一つ追加されます。この行は共通3,157行の集計へ含めません。
候補の刻みだけを変更した三水準では、全canonicalデータと物理provenanceが一致することを確認しました。
入力hashは実行のまま保持し、producerの刻み・観測CSV hash・clock注記だけを物理入力一致の検査から除きました。

最終共通時刻での差は以下です。位置・速度は各IDの三成分差のEuclidean norm、電荷はZの差で、全287 IDを等重みで集計しています。

| case | 位置RMS / 最大 [µm] | 速度RMS / 最大 [m/s] | Z RMS / 最大 [e] |
|---|---:|---:|---:|
| A | 0.847882 / 3.98104 | 0.175750 / 0.866957 | 0.00894292 / 0.0298994 |
| P | 3.92768 / 11.5846 | 0.786955 / 2.31201 | 0.000393298 / 0.00214872 |

この差と、各solverの独立した刻み感度を区別します。以下は0.5→0.25 usの最終共通時刻でのRMS変化です。

| case・solver | 位置 [µm] | 速度 [m/s] | Z [e] |
|---|---:|---:|---:|
| A 候補 | 0.00154110 | 0.0000707539 | 0.000000998146 |
| A native | 0.00420754 | 0.000627725 | 0.00000232805 |
| P 候補 | 0.000734329 | 0.0000348392 | 0.0000000971337 |
| P native | 0.0301536 | 0.00739214 | 0.000000774828 |

1→0.5 usも実行しており、nativeの全時刻RMS差からの経験次数は、Aの位置/速度/Zが約1.71/1.39/2.00、
Pは約0.94/0.96/1.18でした。一律二次収束を仮定したRichardson上界にはしていません。
刻み変更による変化はsolver間差より小さく、少なくとも今回の三水準だけではsolver間差を消せません。

原因を積分誤差だけへ帰属させないため、時刻0のnativeと同一XYZ位置・速度・Zを実production stageへ渡しました。
これはstage結線・入力の診断であり、独立した数式検証の代用品ではありません。287行すべてsupport/applicabilityを満たし、
初期sourceの位置差は最大5.55e-17 m、速度は一致しました。一方で次の差はstepを進める前から存在しました。

| 初期状態での量 | A | P |
|---|---:|---:|
| E primitiveの相対L2差 | 1.04915% | 7.17620% |
| 全加速度の相対L2差 | 1.05775% | 7.26043% |
| 全加速度差RMS [m/s²] | 15,749.0 | 79,574.2 |
| 同じZでの`eZ ΔE/m`のRMS [m/s²] | 15,737.7 | 79,548.3 |
| 上記Coulomb差を引いた残差RMS [m/s²] | 44.9347 | 81.4232 |
| G=dZ/dtの差RMS [1/s] | 930.931 | 42.0448 |

Gの差は主にelectron collectionの転送差へ分解でき、electron項のRMSはA 931.528/s、P 42.1938/sでした。
hashを照合したnative初期probeからGを再構成すると現在nativeのGに相対約1e-15で一致しました。
候補のGとの差はelectron/ion係数差から残差約8.1e-11/s以下で再構成できました。
従って初期加速度ではEのFE→P1転送・補間、初期帯電rateでは入力係数の転送が主要因と支持されます。
全軌道の残差をすべてこの一因へ帰属させた実験ではなく、off-node転送、連成stage、native内部計算法等の差は残ります。

最終readoutは[assess_ap_xyz.py](assess_ap_xyz.py)、ローカルの
[Aのreadout](../../.artifacts/rz_xyz_goal_2026_11_26/ap/pre_event_native_clock/caseA_final_deterministic_readout_v2.json)と
[Pのreadout](../../.artifacts/rz_xyz_goal_2026_11_26/ap/pre_event_native_clock/caseP_final_deterministic_readout_v2.json)です。
各JSONは入力・結果hash、fine counterの生logとの対応、三水準、初期導関数診断と全clockを結び付けています。
これらはGit除外の実行物です。COMSOL二自由度保存解に対するfull3D一致や、3D Brownian・壁作用後のnative比較ではありません。
無noise・非零方位速度・接触前という限定条件では輸送と帯電の対応を測定できましたが、用途別許容は未設定です。
結果へ閾値を合わせたPASS、qualified native parity、物理付着・装置予測の認定は行いません。

### 最終確認・独立レビュー・配布

最終の固定production sourceでverification/scenariosを実行し、**1,483 passed / 1 skipped / 1 warning、718.84 s**でした。
skipはWindowsがopen read handle中のfile置換を拒否する検査で、同じ単体を再実行して理由を確認しました。
warningは既存の不正time-budget拒否testで意図したoverflowです。実Windowsのhandle解放・保持による出版検査は別に実行しています。
外部COMSOL/collision toolsは **168 passed、66.06 s**、最終文書/report試験は **24 passed**でした。
lock、Ruff format/lint、Pyrefly（0 errors）、6 import契約、CC<16、48文書/4 skillsの全gateが成功しています。

開発中の58 failed/1,400 passedという途中実行は最終資格に使いません。basisを継承した旧fixture、
JSON tuple/list、三成分copy・hit/departureの実不備、開発途中のNumba closureを分けて修正しました。
外部試験の最初の8 failed/160 passedも保持し、RZ fixtureのbasis明示と、比較器のreviewed revisionを更新して再実行しました。
比較器の未知revision拒否・2DOF限定・Brownian除外・非零refinement拒否は維持しています。
revision名を自己比較する不要assertは除去し、独立した数値・意味の確認を保持しました。

利用者レビューで結果表示を、実装者/物理レビューで実コードと配布経路を、別の科学レビューで
R0/R1/R2の採用条件、source・stage・event・保存・consumerとA/P診断を確認しました。
根拠のある必須指摘は修正・再実行済みで、新しい実行可能な必須残件は見つかりませんでした。
レビューは[user_review.md](user_review.md)、[distribution_review.md](distribution_review.md)と上記のA/P科学評価に束縛します。

clean wheel SHA-256は`8ff90e5e109a5fc043f772b939cbe24059be50864919c82915fb142c0753aefe`です。
source/wheel/installed byteとMETADATAを照合し、runtime-onlyの空cwdで全7例題、自前CSV、XYZ source生成/展開、
serial/processと元caseなしconsumerを実行しました。Windowsの深いcache path制限は明示した短いcacheで確認し、hidden fallbackは加えていません。
既存P14/B03/P14-Uのsmoke、XYZ 512/4,096粒子のcold/warm・1/2worker計8観測も完了しています。
小型workloadではprocess起動費が支配し、2workerが速いという結果ではありません。owned planと親RSSの観測範囲も区別します。

A/PのXYZは最終ソースで全287粒子・30 msを再実行しました。各`xyz_result_final`はfailure0、
A 522/P 514 boundary events、両case stuck251/escaped36、121 frameです。
inspect --verify、analyze、export、viewを公開CLIから実行し、全公開科学recordのdigestは先の開発時実行とも一致しました。
比較は`ap/current/final_public_workflows.json`へ束縛し、Aの実チャンバー3D表示と回転もChromeで確認しました。

可視reportは既存Data公式prebuiltをWSL/Linux Nodeからbuildし、HTTP配信、desktop/390px、source生成の説明、
stateとgeometryの区別を確認しました。Source/Evidence flowは同じ構成の先行buildで確認しています。最終snapshotは
`010f50126c112dbfb1360d457f56d3c5f8524797ccf5a23c0ee5a96fbebcb935`で、HTTPのsnapshot bytesも一致しています。
過去の品質・性能・COMSOL表は元のsource/projectionへ束縛したままで、新しいXYZ評価値へ読み替えていません。

実行log・hash・確認範囲の一覧は[final_verification.json](final_verification.json)です。
数値/client source、lock、当該study script等79ファイルは感度評価の実行前後で一致し、現在bytesも照合しました。
以下の感度評価と独立式の成功を、正式な誤差上界や装置予測の認定へ昇格しません。

### 実行済みXYZ数値感度と配布

`ap_xyz_sensitivity.py`で、A/P各287 ID、0–5 ms、seed21–28の**80 runを新規実行**しました。
各caseはh=1/0.5/0.25 usをbase depth2で比較し、h=0.25 usではbase depth2/3/4を比較します。
adaptive maxは全て5、源・場・物性・動的帯電と全force・半球散乱・event budgetは固定しました。
各runの実macro数は5,000/10,000/20,000、snapshot knotはありません。全22,960粒子軌道でfailure 0、
5 ms終端のactive/pending/heldも0で、ID・release・terminal ledger・保存clockのcoverageを検査しました。

基点はDへ5/9を掛けた既存native RK4 white-limit近似を各Cartesian成分へ適用する明示companionです。
3D native Brownian covarianceや元の二自由度wallとの等価性を認定する実験ではありません。
immutable planは`.artifacts/rz_xyz_goal_2026_11_26/ap_xyz_sensitivity/plan.json`、SHA-256は
`b3139e746512b4300d086dd454819462b2e8238c81ba5eeefccbc1af2ff5300b`です。
入力・全結果・公開analysis/cohortの集計は同directoryの`runs/{A,P}/{profile}/seed21..28/`、
集約値は`summary.json`、実行一覧は`runs_A.json`/`runs_P.json`です。これらはcloneへ同梱した実データではなく、本workspaceの監査用artifactです。
`source_before.json`/`source_after.json`と各runのhashで、対象79 source/helper/lockファイルの不変を確認しました。

事前に置いた5 ppは最終fateと各boundary捕集割合、50 usはrestricted active-time平均と条件付き捕集時刻中央値の
**粗い用途screenの暫定margin**です。装置の要求精度やformal equivalenceの許容ではありません。
分母は全放出287、重み1です。以下は8 seedの集団指標を平均した値で、粒子ごとの対応path誤差ではありません。

| case | 隣接h/depth比較の最大割合差 [pp] | 同RMST差最大 [us] | 同捕集中央値差最大 [us] | 点推定screenと統計的な限界 |
|---|---:|---:|---:|---|
| A | 1.4373 | 5.2333 | 2.4776 | 全点推定は暫定margin内。24指標×4比較のうち15項目比較は不確かさまで含めたmargin内包が未解像 |
| P | 1.0453 | 4.9392 | 1.6547 | 同じく全点推定は暫定margin内。16項目比較は未解像 |

ここで項目比較は相関があり、独立な96 testという意味ではありません。seedを独立replicaの単位とし、
各profileのSD/SEと近似t区間を保存しました。差の区間はprofileごとの97.5%区間半幅を加える保守的な構成で、
profile間の独立性や同一Brownian pathを仮定していません。多重項目を同時に保証する区間でもありません。
とくにboundary8/33等では差の区間が±5 ppを跨ぎます。点推定screenの`PASS`を、
統計的equivalence、収束済み、native parityの一括`PASS`へ読み替えません。

h=1 us/base2からh=0.25 us/base4への比較は次の通りです。

| case | boundary別捕集割合の最大差 [pp] | RMST [us] | 捕集中央値のseed平均 [us] | active curve最大差 [pp] | 無条件捕集CDF最大差 [pp] |
|---|---:|---:|---:|---:|---:|
| A | 0.6969（boundary37） | 182.2078→189.1207 | 140.5503→142.0972 | 2.9617 | 3.4408 |
| P | 0.5662（boundary8） | 182.3883→188.4234 | 139.8286→139.6613 | 1.6551 | 2.7439 |

RMSTは各粒子のreleaseからterminalまでを5 msで制限したactive時間の平均です。
捕集中央値はstuck粒子に条件付けた各seedの中央値を平均しており、全放出の到達時刻分位とは異なります。
行政的な打切りとfailureを混ぜず、今回の全sampleは5 ms前に終端へ達しました。

保存100 usにおけるown-active速度中央値のseed平均は、Aで1142.14→1138.30 m/s、Pで1151.33→1146.09 m/sです。
同charge中央値はAで−7.1322→−7.1138 e、Pで−8.7328→−8.4883 eでした。
対応するactive人数のseed平均はAで189.625→193.375、Pで187.25→189.125で、各自のsurvivorに条件付けています。
全clockのp10/p50/p90・平均・coverageとseedのばらつきは`summary.json`の`frames`へ保持し、
これらへ未登録の速度/電荷marginを後付けして合否判定していません。

finest hでbase depthを増やした時、Aの最終fate/boundary countは同じ、Pではbase2→3で捕集先の平均差0.04355 ppが残りました。
macroごとのOU増分を条件付きで共有し、wall候補をmax depth5へ細分するため、base depth変更が選択観測量へほぼ現れない場合もあります。
これは数値pathの有限解像度で観測した小さな感度であり、連続OUのfirst-passage、zero miss、任意のpath/depth精度を保証しません。
背景mesh/recovery、model差、未実施のnative確率参照はこの実験で消えていません。

結論は、**固定したこのXYZ companionの大局的輸送に関する点推定変化は暫定screen内だったが、
8 seedでは一部の停止先割合のprecisionまで解決しておらず、formal収束・等価性は未認定**です。
結果を通すための追加seed、margin拡大、物理係数のfitは行っていません。

clean wheel・runtime-only空cwd・全7例題・自前XYZ source生成/展開と、既存/XYZ性能確認を完了しました。
最初の深いWindows環境pathでNumba cacheの長さ制限を検出し、明示した短いtask-owned cacheで同じwheelを再確認しました。
失敗logを保持し、productionへの隠れたfallbackは追加していません。詳細と測定値はdistribution_reviewを参照します。

## 完成範囲と、追加評価が必要になる条件

静的RZ背景からの実XYZ輸送、対応する8 forceカテゴリ・連続Z・三成分OU、回転面point hitと確率壁、
source生成/方位展開、保存/復旧、結果だけの集計/交換/表示と配布までを完成しました。
既存2D回帰・独立oracle・公開利用・A/P感度を確認し、実装可能な必須残件は残していません。

一方、以下はこの実行結果の限界または別の能力です。

- 8 seedでは一部停止先の不確かさが暫定margin内に収まらず、統計的等価性・厳密収束は未認定です。
  より厳しい用途budgetを要求する場合は、対象observableと精度設計を先に固定して独立ensembleを追加します。
- A/Pのnative比較は無noise・非零方位速度・接触前に限定します。3D Brownian/壁後のnative対応には
  同じ三自由度・noise/wall modelの参照と、native側の数値/統計評価が別途必要です。
- 直接3D mesh/field、XYZ時間場、swirl、finite-radius接触、moving geometry、自己無撞着plasmaは未対応です。
  後続の採用範囲と受入は実装計画を参照し、既存2Dの能力を暗黙転用しません。
- Linux solver/remote CI、全scale性能、Release公開、実験によるadhesion/装置予測は今回未実施です。
- 以前の旧生成物28対象の手動削除は、利用者の未実行回答を保持します。自動承認の拒否による外部操作待ちで、
  本拡張の入力/native/実行環境は削除対象ではありません。利用者の実行後に当該整理記録の保持hashと現存を再確認します。

通常の再開はこの記録と実物のidentityを照合して行います。COMSOLを通常利用の実行依存に戻しません。

## Source準備と保存結果clientの実行確認

独立した公開入口で、体積分布からの生成、既存行の方位展開、通常case出版、
XYZ実行、結果だけを使った集計・交換・表示を確認しました。実行数値のreceiptは
[source_consumer_verification.json](source_consumer_verification.json)です。
以下の`.artifacts`は本workspaceの実行物であり、cloneに同梱した入力やnative観測という意味ではありません。

```powershell
uv run --locked chamber-particles inputs source-generate .artifacts/xyz_source_public_workflow_20261126/generation.yaml -o .artifacts/xyz_source_public_workflow_20261126/generated --json
uv run --locked chamber-particles create .artifacts/xyz_source_public_workflow_20261126/recipe.yaml -o .artifacts/xyz_source_public_workflow_20261126/case --json
uv run --locked chamber-particles check .artifacts/xyz_source_public_workflow_20261126/case/case.yaml --json
uv run --locked chamber-particles run .artifacts/xyz_source_public_workflow_20261126/case/case.yaml -o .artifacts/xyz_source_public_workflow_20261126/result --json
uv run --locked chamber-particles analyze .artifacts/xyz_source_public_workflow_20261126/result --radial-bin-edges-m 1,1.5,2 --azimuth-bin-edges-rad 0,3.141592653589793,6.283185307179586 --axial-bin-edges-m 0,0.5,1 --surface-boundary-ids 20 --flux-window-s 0,1 -o .artifacts/xyz_source_public_workflow_20261126/summary.json --json
uv run --locked chamber-particles export .artifacts/xyz_source_public_workflow_20261126/result -o .artifacts/xyz_source_public_workflow_20261126/export --json
uv run --locked chamber-particles view .artifacts/xyz_source_public_workflow_20261126/result -o .artifacts/xyz_source_public_workflow_20261126/view --detail --surface-angular-sectors 12 --json
uv run --locked chamber-particles inspect .artifacts/xyz_source_public_workflow_20261126/result --verify --json
uv run --locked chamber-particles inputs source-expand .artifacts/xyz_source_public_workflow_20261126/expand.yaml -o .artifacts/xyz_source_public_workflow_20261126/expanded --json
```

r=1～2 m、z=0～1 mの解析用annulusに32粒子を生成し、密度1/m³の総粒子数3πを
physical-particle-count weightへ保持しました。速度は明示した径方向1 m/sです。
32粒子が一回ずつ外筒boundary20から流出し、failureは0でした。
独立式`hit_time=2-r0`との差最大8.688605390716475e-13 sは、設定したgeometry許容と
各eventのlocalization budget内です。hit位置成分差最大4.440892098500626e-16 m、
集計volume=3π m³、外筒area=4π m²も独立式と一致しました。
保存active数は32→22→16→0です。case directoryを一時的に改名した状態で
analyze/export/view/inspectを実行し、その後元へ戻しました。
方位展開は32親→64子、親子対応CSV、release保持、重み保存を確認しました。
子数を独立sample数へ読み替えません。

XYZのcase設定では全material wallへ`contact_geometry: particle_center`を明示しました。
一般のfinite-radius既定値のままのcaseがcheckで拒否されることも確認しています。
contact-radiusの物性値だけではcontact lawを選択しません。

保存RZ軌道の回転表示と、交換用の通常surface meshは3D solveから独立した公開操作です。
次の例は通常の`rz-charged`を新規実行した保存結果に適用し、resultのstate幅2を保持しました。

```powershell
uv run --locked chamber-particles init .artifacts/rz_saved_path_public_20261126/case --example rz-charged --json
uv run --locked chamber-particles run .artifacts/rz_saved_path_public_20261126/case/case.yaml -o .artifacts/rz_saved_path_public_20261126/result --json
uv run --locked chamber-particles view .artifacts/rz_saved_path_public_20261126/result -o .artifacts/rz_saved_path_public_20261126/view --detail --revolution-angles-rad 0,1.5707963267948966 --surface-angular-sectors 12 --json
uv run --locked chamber-particles export .artifacts/rz_saved_path_public_20261126/result -o .artifacts/rz_saved_path_public_20261126/export --surface-angular-sectors 12 --json
```

1親・5保存時刻を同じ固定角0/π/2へ埋め込み、2表示copyを作りました。
親ID・元weight・元母集団は変えず、欠けた方位運動・Brownian運動は推定していません。
meshは48頂点・96三角形でfacet/boundary/group/material対応を保持します。
軸fan・共有seam・向き・解析polyhedron体積は独立testで確認しました。
HTMLのpayloadと科学量は確認しましたが、今回このownerではbrowser描画を目視していません。

関連ownerの統合実行は141 passed / 1 skipped（21.48 s）でした。
対象はresult tools、canonical/source、source builder、output/integrity、分布生成、XYZ consumerです。
Ruff成功、対象Pyrefly 0 errors、全source complexity gate成功です。
同じcommandの成功をnative3DOF比較やmesh/step収束の認定へ広げていません。

同ownerの通読で、capture windowへfinal snapshot時刻を使う誤りを修正しました。
現在は既存event ledgerのterminal時刻を使い、全final時刻1 sに対してcapture .5/.75 sを
半開window [.5,.75)で区別する独立testと、欠損capture ledgerでは物理密度を出さない検査を実行しました。
Python reportと保存JSONのcomponent/selector/bin/window表現も統一しました。
関連のpublication/result-tools/XYZ consumer/field-preprocessorは112 passed（17.46 s）です。
XYZ summaryは`summary_current.json`へ再出力しました。保存RZの追加view/exportもcaseを一時改名して
実行し、`view_result_only` / `export_result_only`へ出版した後にcaseを戻しています。

## cloneへ同梱した結果・図（2026-12-07追加）

上記の`.artifacts`はGit除外のままです。主要な集計と図だけを[results/](results/)へbyteコピーし、cloneから読めるようにしました。
入力case、全result HDF5、80 runの個別結果、native exportの全量は同梱していません。数値・図は再計算しておらず、認定範囲も変えていません。

| 同梱物 | 元の場所（`.artifacts/`以下） |
|---|---|
| [A](results/ap/caseA/xyz_view_final/index.html)／[P](results/ap/caseP/xyz_view_final/index.html)の全287粒子・30 ms XYZ view、`xyz_summary_final.json`、`baseline_comparison.json`、[公開操作の一巡](results/ap/final_public_workflows.json) | `rz_xyz_goal_2026_11_26/ap/current/` |
| native3DOF対応問題の最終readout（[A](results/pre_event_native_clock/caseA_final_deterministic_readout_v2.json)／[P](results/pre_event_native_clock/caseP_final_deterministic_readout_v2.json)）、[wall counterの根拠](results/native_xyz/native_hit_evidence.json) | `rz_xyz_goal_2026_11_26/ap/pre_event_native_clock/`、`native_xyz/` |
| 80 run感度の[集約値](results/ap_xyz_sensitivity/summary.json)、plan、実行一覧 | `rz_xyz_goal_2026_11_26/ap_xyz_sensitivity/` |
| XYZ性能測定の[集約](results/distribution/xyz_measurement.json) | `rz_xyz_goal_2026_11_26/distribution/xyz_measurement_final/` |
| installed wheel、利用者レビュー、source生成、保存RZ回転表示の各[view](results/views/) | `rz_xyz_goal_2026_11_26/distribution/`、`user_review/`、`xyz_source_public_workflow_20261126/`、`rz_saved_path_public_20261126/` |
