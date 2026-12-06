# chamber-particles 0.5.0 alpha

入力の準備から結果の解釈・再利用まで、同じwheelのCLIとPythonで実行します。
coreの公開操作は `load_case`、`check_case`、`simulate`、`open_result` の四つです。

静的RZ場を参照するXYZ粒子運動を同じengineへ接続しました。`rz-xyz-charged`と`rz-xyz-brownian`の編集可能例から、
非零方位速度、回転面hit、三成分joint OUと連成帯電、結果だけのXYZ/RZ利用へ進めます。
源の分布生成・方位展開、保存RZ軌道の表示用回転とsurface mesh exportは別の操作として提供します。
対応model、点接触・静的no-swirl等のprofile条件は[対応範囲](docs/support_and_errors.md)を参照してください。

- `init --example rz-charged`は既存例題と同じ事実から編集可能なgeometry/field CSVとmappingを作ります。
  編集したfieldをimportし、source recipeへ渡して自分の入力で計算できます。
- `inspect`はsourceのrelease名・table・種別・粒子数と、boundary ID/group/materialの対応を示します。
  `analyze/export/view`は同じcohortを使い、`--source-names`と`--particle-ids-file`でも選択できます。
- viewの詳細表示対象は `--focus-particle-id` / `focus_particle_id` です。
- source CSVの解釈とhashは同じbytesに束縛します。明示された派生field群は、primitive・layout・clock・
  parameter・物性・全outputの対応を入力出版前に検査します。独立prescribed fieldへ推測した依存を加えません。
- modelの解決済みidentity・field role・scalarは一つのrecordから説明と実行へ渡します。
  stage算術、全域bound、局所適用域証明、noiseの役割を分け、親の説明用planをworkerへ渡しません。
- result schema **6**はstate幅と基底をcontextへ保持し、全commit prefixのhashをcheckpointへ保持します。resumeとsealは全prefixを照合し、
  readerは同じopen handleでhashとHDF5読取りを行います。`inspect --verify` / `verify_contents()`で全payloadを確認できます。
  固定identityと操作の検証範囲は別receiptです。byte integrityは科学的精度認定ではありません。
- 保存COMSOL集団比較はtime group昇順のCSVを逐次処理します。同じ時刻内のID順は自由です。
  全時刻×全粒子のhistory配列は作りません。欠損、原因不明の消失、candidate escape/failureを区別します。

case YAML **3**、canonical data **4**、source CSV/recipe **2**、生成/展開設定 **1**、CSV importer設定 **5**、checkpoint particle配列 **3**を使います。
CSV importerはfield別の静的・離散時刻snapshotを読み、時間補間は計算stageで行います。
field cacheのsource identityは値・layout・座標・時計をまとめて束縛します。
旧resultと旧partialは受理しません。必要な旧科学列は元環境でexportするか、元入力から再実行してください。
数値式・event順・RNGの意味を変える変更は、構造の再編と区別して検証します。

変更前後の科学payload、実行済みgate・benchmark・配布確認、三観点のレビューと未確認範囲は
[静的XYZの実装・確認記録](evidence/rz_xyz_2026_11_26/README.md)が所有します。以前の
[撤去・確認記録](evidence/retire_obsolete_2026_11_25/README.md)は当時の確認範囲に保持します。
以前の[再構成記録](evidence/restructure_existing_2026_11_25/README.md)と
[foundation記録](evidence/foundation_2026_11_23/README.md)は当時のsourceに束縛された証拠です。
過去の資格・native観測を現行sourceへ付け替えません。Git push、remote CI、tag、Release/registry公開は
local確認と別の実施事項です。利用手順は[README](README.md)を参照してください。

直接3D geometry/field、XYZ時間場、全材料/浮遊電場、GPU、動的wall charging、場feedbackは条件付きbacklogです。
数値stickは実付着、computational countは物理fluxの認定ではありません。
利用ライセンスは設定しておらず、再利用条件は権利者の明示許諾が必要です。
