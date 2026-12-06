# Chamber Particles 0.5.0

外部の形状・場・粒子源を使い、粒子の運動・帯電・境界イベントを計算するPython 3.12基盤です。
**alpha版**で、通常の入力作成・検査・実行・解析・表示を同じwheelのCLIとPythonから使えます。
Cartesian XY、RZ meridionalに加え、静的RZ背景場を参照する三成分XYZ粒子運動を扱います。
COMSOLやソースcheckoutは通常利用の前提ではありません。

## 例題を実行する

source checkoutでは、repository rootから`particle_platform_redesign/solver/`へ移動して実行します。
この節以降の`uv run --locked`も同じdirectoryを作業場所とします。再実行時は新しい出力先を指定してください。

```console
cd particle_platform_redesign/solver
uv sync --locked
uv run --locked python -m chamber_particles models --category electric
uv run --locked python -m chamber_particles init .artifacts/quickstart/input --example xy-ballistic
uv run --locked python -m chamber_particles check .artifacts/quickstart/input/case.yaml
uv run --locked python -m chamber_particles run .artifacts/quickstart/input/case.yaml -o .artifacts/quickstart/result
uv run --locked python -m chamber_particles inspect .artifacts/quickstart/result
uv run --locked python -m chamber_particles analyze .artifacts/quickstart/result -o .artifacts/quickstart/summary.json
uv run --locked python -m chamber_particles export .artifacts/quickstart/result -o .artifacts/quickstart/export
uv run --locked python -m chamber_particles view .artifacts/quickstart/result -o .artifacts/quickstart/view --detail
```

このXY例は1粒子、境界イベント1件、failure 0件、最終`stuck`です。
`case.yaml`に設定、`case.h5`にcanonical入力、`particles.csv`に実現source、`recipe.yaml`に再作成手順が入ります。
これらは全て作成・検査できてから一つのdirectoryとして公開されます。
CSVやrecipeを編集したら別directoryへ作り直します。

```console
uv run --locked python -m chamber_particles create .artifacts/quickstart/input/recipe.yaml -o .artifacts/quickstart/edited
```

`chamber-particles` console commandも同じdispatcherです。通常出力は整形JSON、`--json`でcompact JSONです。
各command/subcommandで`--help`を使えます。
`models --json`は必須fieldのunit/basisと`value_constraint`（finite／positive／nonnegative）を示します。
これらは入力の必要条件であり、modelの連成・適用域・charge invariantを含む実行対応は`check`で調べます。
`check`はfield query座標、運動stateの成分、axis policyとfield別clockを示します。
準備が通ることと、用途に必要な精度が確認されることは別です。

配布wheelが手元にある場合、空の作業directoryでも次のように使えます。wheel pathは実ファイルへ置き換えます。

```console
uv run --no-project --python 3.12 --with /path/to/chamber_particles-0.5.0-py3-none-any.whl python -m chamber_particles init input --example xy-ballistic
```

以後も同じ`uv run --no-project --python 3.12 --with WHEEL`で`check`、`run`、`analyze`等を呼べます。
これはwheelの利用手順であり、registryやReleaseへの公開済みを意味しません。

| `init --example` | 内容 |
|---|---|
| `xy-ballistic` | XY直進と付着。場は不要 |
| `rz-charged` | RZで固定電荷と一様電場。編集用geometry/field CSVとmappingも保存 |
| `rz-xyz-charged` | 静的RZ電場とXYZ source。非零方位速度、円筒への到達。編集用RZ geometry/field CSVとXYZ source CSV |
| `rz-xyz-brownian` | RZ背景気体と三成分XYZの線形Epstein・FDT joint OU・反射壁 |
| `xy-time-field` | 固定topologyの線形時間電場。編集用geometry・snapshot CSV・mappingも保存 |
| `brownian-wall` | Epstein drag、FDT Brownian、反射壁 |
| `reduced-electrostatic` | 小型RZの縮約電場生成と輸送。編集用`thermal.h5`、`builder.yaml`も保存 |

例題は機能の説明です。粒径、物性、step、壁則を別装置のdefaultにしません。

## 静的RZ場でXYZ粒子を計算する

`motion.mode: axisymmetric_rz_xyz`は、RZ形状・場を参照し、位置と速度をXYZで時間発展させます。
軸対称なのは背景であり、粒子源の局在方位や粒子の方位速度は制限しません。軸通過にRZ meridionalのfoldを適用しません。
「定常場」でも、放出・輸送・捕集により粒子分布は時間変化します。定常粒子人口の成立はrateと収支・観測窓の別の評価です。

```console
uv run --locked chamber-particles init .artifacts/xyz/input --example rz-xyz-charged
uv run --locked chamber-particles check .artifacts/xyz/input/case.yaml
uv run --locked chamber-particles run .artifacts/xyz/input/case.yaml -o .artifacts/xyz/result
uv run --locked chamber-particles export .artifacts/xyz/result -o .artifacts/xyz/export --surface-angular-sectors 24
uv run --locked chamber-particles view .artifacts/xyz/result -o .artifacts/xyz/view --detail
```

`view/index.html`は実XYZ結果と回転surfaceの対話表示、同じpackageのSVGはRZ投影と実eventです。
表示用surface分割を変えても、計算のfirst hitは解析的な回転面を使います。
例題の`particles.csv`は位置・速度を各三列で保持し、recipeのsource設定が`state_basis: cartesian_xyz`を明示します。
RZのscalar/vector場は二次元layoutのまま渡し、XYZ評価用の別場を複製しません。

現在のprofileはglobal z軸、静止形状、静的no-swirl背景、点接触です。
全境界に`contact_geometry: particle_center`を明示し、sourceの`contact_radius_m`は0とします。
drag径・電気半径・排除体積は独立した入力です。有限半径・periodic・時間変化場・未対応modelはprepareで拒否します。
対応motionは`models`のdescriptor、正確な条件は[support and errors](docs/support_and_errors.md)を参照してください。

## 自分の入力を作る

geometry・fieldのcanonical bundleをPythonで作るか、CSVを明示mappingでimportします。
`inputs import-csv`は静止XY/RZ mesh上のselected nodal scalar/vectorを、静的または離散時刻の系列として扱います。
tri3と明示Q1 quadからのP1変換を使い、fieldごとに異なる時刻列も指定できます。設定format 5の`provider: csv`は自分のCSV、`provider: comsol`は同定済みCOMSOL exportです。
後者だけがdataset/solution/memberのnative lineageを要求します。両者ともunit・basis・domain/side・supportを明記し、
field欠損をゼロや最近傍で埋めません。

`init --example rz-charged`、`rz-xyz-charged`、`xy-time-field`は、自分の場へ置き換えるための`field-input/`、
`field-mapping.yaml`、`field-recipe.yaml`も生成します。`rz-charged`と`rz-xyz-charged`は静的RZ場、
`xy-time-field`は時系列XY場の完全な編集例です。
mappingの各fieldに、静的なら`time_s: null`の1ファイル、時間場なら有限な狭義単調増加時刻の複数ファイルを指定します。
各snapshotのID・座標を同じmeshと照合し、runの全時間域を覆うかは`create/check`で確認します。
場の時刻間隔と粒子dt・保存時刻は別の設定で、時間場は既存の実stage評価へ接続されます。
生成したdirectoryから次を実行し、CSV、unit/basis、source、settingsを目的に合わせて変更します。

```console
uv run --locked python -m chamber_particles inputs import-csv field-mapping.yaml background
uv run --locked python -m chamber_particles create field-recipe.yaml -o ../field-rebuilt
```

```console
uv run --locked python -m chamber_particles inputs import-csv mapping.yaml background
uv run --locked python -m chamber_particles create recipe.yaml -o input
uv run --locked python -m chamber_particles check input/case.yaml --workers 1
```

producerは新しいdirectoryへ`bundle.h5`と`report.json`を一緒に公開します。
recipeはformat 2で、`input_bundle`、`sources`、`settings`を持ちます。pathはrecipeからの相対pathです。
`settings`は通常のcase YAML documentで、`case`にはnameだけを指定できます。
publisherがcanonical writerのhashとdata pathを埋め、公開`load_case`と`check_case`を通してから公開します。
利用者がhashを手計算したり、既存ケースをtemplateとして用意したりする必要はありません。

```yaml
format_version: 2
input_bundle: background/bundle.h5
sources:
  - csv: particles.csv
    configuration: source.yaml
settings:
  format_version: 3
  case: {name: my_case}
  # motion/time/solver/resources/physics/sources/boundaries/outputを明記する。
  # 完全な編集例はinitで生成したrecipe.yamlを参照。
```

`sources`は完成bundleへ含めるtableの全量です。CSVで作るtable、または
`- existing_table: table_name`で明示した既存tableだけを保持し、未記載tableは除きます。
`settings.sources`は、その中から実際に放出するtableを選びます。format 1の暗黙overlayは受理しません。

source configurationはformat 2、`kind: table`または`kind: surface`です。
ID、release time、位置またはcanonical facet row/strict-interior parameter、速度、電荷、質量、drag/contact/electric寸法、
排除体積、weight、materialを相関のある実現rowとして与えます。空のbundleへ最初のsourceを追加できます。
物性の暗黙継承はありません。必要な場合だけ`inherit_from: {table: existing, join: particle_id}`を要求し、
同じcohort・物性authorityであることを別途確認します。ID整数の一致だけで同じ物理sourceと認定しません。
[source producer](src/chamber_particles_tools/source_builder/README.md)と
[CSV adapter](src/chamber_particles_tools/csv_import/README.md)が詳細を所有します。

密度や面放出rateから源を作る場合は`inputs source-generate`、既存RZ/XYZ rowsを方位展開する場合は
`inputs source-expand`を使います。どちらも`bundle.h5`、生成report、親子/生成対応CSVを新規directoryへ出版し、
通常recipeの`input_bundle`と`existing_table`で`create/check/run`へ渡します。

```console
uv run --locked chamber-particles inputs source-generate generation.yaml -o generated-source
uv run --locked chamber-particles inputs source-expand expansion.yaml -o expanded-source
```

完全な設定例・測度・受理条件は上記source producer文書にあります。現在はRZの一定/P1密度、一定面放出rate、
明示した角度区間・速度・物性を扱います。体積は`r dr dtheta dz`、表面は`r ds dtheta`で生成し、
局所密度、sector人口、全周人口の再配分を区別します。計算粒子数と物理人口は別入力です。
方位展開は親weightを子へ分配し、コピー数を独立標本数や新しい物理粒子数へ加算しません。

場の生成・変換も同じCLIにあります。出力bundleをrecipeの`input_bundle`へ指定してrunnable caseを作ります。

```console
uv run --locked python -m chamber_particles inputs cache cache.yaml cached
uv run --locked python -m chamber_particles inputs electrostatic check builder.yaml
uv run --locked python -m chamber_particles inputs electrostatic build builder.yaml electric
```

cacheは明示した誤差・support・資源条件を満たす変換だけを公開します。
reportと保存provenanceのsource field identityは、値・layout・座標・時計をまとめて識別します。
electrostaticは静的gas-only RZ、conforming P1、明示境界電位と縮約plasma closureです。
全材料・浮遊導体のV/Q連成や一般COMSOL代替は含みません。電場変更後にcharge/ion/DEP係数の再生成が必要なmodelでは、
その依存producerも明示して更新します。電場だけを交換して旧係数を残す操作を同じ問題と扱いません。

## Pythonで使う

計算coreの公開操作は4つです。`check_case`は`simulate`と同じprepareで対応条件とmemory planを調べ、
worker起動、粒子更新、writer開始をしません。検査成功は収束精度や物理妥当性の認定とは別です。

```python
from chamber_particles import check_case, load_case, open_result, simulate
from chamber_particles_tools.inputs import init_example
from chamber_particles_tools.analysis import summarize_result, export_result
from chamber_particles_tools.visualization import render_result


def main():
    created = init_example("xy-ballistic", "input")
    case = load_case(created.case_path)
    print(check_case(case, workers=1))
    simulate(case, "result", workers=1)
    result = open_result("result")
    print(result.read_context().coordinate_system)
    print(summarize_result("result"))
    export_result("result", "export")
    render_result("result", "view", detail=True)


if __name__ == "__main__":
    main()
```

自分の`DataBundle`には`inputs.create_case(bundle, settings, output_directory)`を使います。
source tableはbundleに、実行するreleaseはsettingsに持たせます。
`create_from_configuration(recipe_path, output_directory)`はCLI `create`と同じです。
canonical writer/parserは`chamber_particles.case_format`が所有し、clientは物理validatorや数値engineを複製しません。

`workers`の既定は1。複数processのPython scriptにはmain guardを付けます。
worker数は実行資源で、caseの数値設定に含めません。親が時計・release・single writer・checkpointを所有し、
各workerが排他的粒子群を更新します。活動粒子のmacroステップごとに同期します。
速度・memoryの条件は[性能文書](docs/parallel_execution_plan.md)を参照してください。

## 保存結果を再利用する

case YAMLはformat 3、canonical dataはschema 4、結果はschema 6、contextはrevision 3、checkpointはlayout 3です。
結果のimmutable `context.h5`は元case/dataのhash、geometry、境界・source意味、basis/unitをbindします。
背景field、完全な初期source、full traceはcontextへ複製しません。
`open_result(...).read_context()`で読み、元caseなしで解析・geometry表示できます。
旧結果の互換readerはなく、新版で再生成するか当時の環境でexportします。

`analyze -o`は完成したJSONだけを新規公開し、既存fileを上書きしません。公開前の失敗では公開先を残さず再試行できます。
同一filesystemのhard linkによる原子的公開を使い、非対応のfilesystemでは明示的に失敗します。
公開後に一時fileの削除だけが失敗した場合は、完成JSONを保持し、公開済みであることと後処理の失敗をerrorに明示します。
旧実行の不完全JSONが既にある場合は、新しい出力名を使うか、内容を確認して不要なfileを除いてから再実行してください。

`analyze`は全選択粒子のfate、source別coverage、繰返し境界interaction、first hit、terminal結果、保存active曲線を区別します。
`inspect`はsource ID・release名・table名・kind・計算粒子数、boundary ID・group・materialと境界lawの対応を示します。
同じboundary IDが複数groupに属する場合も全対応を残します。名前から物理的な接着は推定しません。
`analyze`、`export`、`view`は共通の`--source-names NAME,...`または`--source-ids ID,...`と、
`--particle-ids ID,...`または`--particle-ids-file ids.csv`を交差して同じexact cohortを指定できます。
source名は設定のrelease名であり、canonical table名ではありません。名前のリストはCSV形式で、commaを含む名前はCSVのdouble quoteで囲みます。
histogramのbin edgesはSIで明示します。
ID fileはUTF-8 CSVの単一header `particle_id`、以後一行一整数です。大きなint64 IDをfloat64へ変換せず、
重複、範囲外、未知IDは拒否します。headerだけなら空の選択です。receiptにfileのSHA-256とrow数を残します。
`export`はfinal、保存frames/probes、boundary interactionsとidentity receiptを出力します。
`view`はgeometryと全選択人口の最終占有、実eventを表示し、`--detail`か`--focus-particle-id ID`で保存軌道を追加します。
focusは選択済み母集団内のdetail指定で、母集団を変更しません。
表示点数の上限はreceiptへ記録し、統計の母集団を表示sampleへ置き換えません。

XYZ exportはx/y/zと三成分速度を一次記録とし、r/theta/vr/vthetaを導出します。軸上の未定義な方位量は空欄です。
`analyze`の`--radial-bin-edges-m`、`--azimuth-bin-edges-rad`、`--axial-bin-edges-m`で方位・体積分布を指定できます。
`--surface-boundary-ids`と`--flux-window-s`は捕集面と時間窓を明示します。bin体積・面積とcoverage、source weight意味を記録し、
物理数のweightと必要coverageがない場合は物理密度/fluxを返しません。停止・捕集の時刻はterminal event、最終snapshot時刻とは区別します。

保存済みRZ meridional結果の表示だけを回転する場合は、`view --revolution-angles-rad 0,1.5707963267948966`を指定します。
同じ親trackを固定角へ埋め込んだ表示であり、新しいXYZ軌道計算ではありません。元のID・weight・欠損区切りを保持します。

Pythonではpathに加えて、開いた`ResultView`または一度選択した`ResultCohort`をそのまま渡せます。
同じ母集団の解析・export・表示を連続実行する場合は、次のようにfinal/contextの読込みとID選択を共用します。

```python
from chamber_particles import open_result
from chamber_particles_tools.analysis import export_result, summarize_result
from chamber_particles_tools.selection import select_result
from chamber_particles_tools.visualization import render_result

cohort = select_result(open_result("result"))  # 全粒子。必要ならsource_names/particle_ids_fileを指定。
summary = summarize_result(cohort)
export_result(cohort, "selected-export")
render_result(cohort, "selected-view")
```

cohortの選択は確定済みです。別の選択は`select_result(cohort.result, ...)`で作ります。
独立したCLI/path呼出しは、その都度通常の結果整合検査を通ります。
`ResultView.manifest`は入れ子まで読み取り専用で、JSON保存や編集には独立copyの`manifest_document()`を使います。
派生成果物のidentityは`source_identity()`が所有し、consumerが異なるhash規則を定義しません。
identityと検査範囲は別です。通常操作のreceiptは消費したfile bytesの検査範囲を記録します。
全payloadを検査する場合は`inspect RESULT --verify`または`ResultView.verify_contents()`を使います。
exportは新規directory、viewは新規または空directoryへ、receiptを含む全成果物を完成させてから公開します。
途中失敗では不完全な成果物を公開せず、完成済みdirectoryへの再出力は拒否します。

stuck/heldは数値的な境界結果です。adhesion、deposit mass、濃度・fluxには適切なsource weight/rateと物理モデルが必要です。
反射を含む全interaction数、初回到達、終端capture数は別量です。保存点の線分は未保存bounceやBrownian軌道を再構成しません。

## 仕様と検証

| 内容 | 正本 |
|---|---|
| canonical入力と設定 | [case format](docs/case_format.md) |
| context・結果・checkpoint | [result format](docs/result_format.md) |
| 物理式・revision・適用域 | [physics models](docs/physics_models.md) |
| 積分・event・Brownian・RNG | [numerics](docs/numerics.md) |
| 対応組合せとerror | [support and errors](docs/support_and_errors.md) |

解析解・manufactured case・独立OU reference・収束試験・公開API scenarioとinstalled-wheel flowで検証します。
live COMSOLと開発V&Vは`tools/vv/`へ分離します。保存COMSOLとの実用的な輸送・人口対応は、その観測量とcohortの主張です。
同一Brownian path、native全方程式の数値的認定、装置予測の実験妥当性へ広げません。
[COMSOL評価方法](../vv_methodology.md)が判定の意味を所有します。

開発はこの独立projectのlocked uv環境で行います。変更に応じた品質・科学・配布確認のコマンドと
完了条件は[品質手順](../quality_tooling_plan.md)が所有します。文書変更の確認と新しい数値方式の認定を区別します。

責務と変更規則は[AGENTS.md](../AGENTS.md)、未達事項と拡張条件は[implementation plan](../implementation_plan.md)、
変更と配布状況は[release notes](RELEASE_NOTES.md)、今回の整理・確認・保持資料は[現行経路への統一記録](evidence/retire_obsolete_2026_11_25/README.md)を参照してください。
以前の[基盤確認記録](evidence/foundation_2026_11_23/README.md)は当時のsourceと条件に限定されます。
現在の仕様だけを受理します。過去の科学・性能・Release資格は当時のsourceへ限定します。
