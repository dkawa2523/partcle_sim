# 現行経路への統一と不要物撤去の実行記録

現行のXY/RZ・静的/固定topology線形時間場について、入力作成から計算・結果再利用、外部V&V、品質・測定・文書まで調べました。
**コードの整理と実行確認は完了、旧生成物28対象の削除は手動操作待ちです。**
自動承認レビューは、検査済みの単一絶対path・単一22-byte非recursive fileの削除も実行前に `blocked by policy` で拒否しました。追加理由は返されていません。
利用者はまだ実行していないと回答しています。撤去済みとは扱わず、手動後の現存・保持hash確認を残しています。

現行の責務は[architecture](../../../architecture_proposal.md)、通常利用は[solver README](../../README.md)、
形式・物理・数値規則は各owner文書が所有します。本記録は撤去判断・実行範囲と根拠を所有し、AGENTSへ日誌や禁止事項を増やしていません。

## 対象と調査判断

名前・日付・静的未参照だけで廃止しません。公開入口、format、登録、動的呼出し、実際のcallerと入力を照合しました。
基点は `d8d8bbf9c02939d6e283fe016244bf4b2c16e342` と開始時点の未コミット変更です。
実行sourceは[verification.json](verification.json)の201 filesで、wheel/source/installedの70 Python filesも照合しています。

| 領域 | 確認した経路・判断 |
|---|---|
| 公開API/CLI・設定/登録 | models/init/create/check/run/inspect/analyze/export/viewと入力clientを追跡。四つのcore操作と一つのengineを維持。未知key/versionを現在のallowlistで拒否し、旧reader/aliasへ読替える経路はない |
| canonical・geometry・fields/time | case/data3、regular/P1/Q1、XY/RZのquery/motion/axis、static/線形時間とsupport。値だけを識別した旧field hashを撤去し、実layout・座標・clockの結線へ統一 |
| source/physics/stage/event | realized internal/surface、独立物性、catalog・同stage連成、bounds/proposal/hit/remainderを追跡。今回の3 production変更はcache identityとrevisionのみ。残る67/70 filesは開始時点とbytes同一で、物理・積分・RNGを変更していない |
| 状態・保存・process・consumer | release/accepted state、checkpoint/resume、single writer、immutable context/cohortを維持。元caseなしの解析/export/view、worker identity・cleanupを実行 |
| 通常入力・外部V&V | CSV5、source/recipe/cache/builder2を現行入口へ接続。IDなし外部CSVはnative exportで実使用されるためexactly-one全単射を維持。外部CSVのactive-state envelope readerも現用2callerがあり維持 |
| 検証・診断・契約 | 古いaliasだけの拒否確認を撤去し、共用scheduleの旧key重複1件を削減。必要な未知入力・version・motion検査、独立式/解析/OU/event・I/O障害検査は維持。依存契約の重複1組だけ削り固有121組を維持 |
| 性能測定 | 8 runnerは固有の質問を持つ。計測と結果identityの重複を除去し、入力・実行・独立参照・評価・生成結果を区別して全8種類を小型条件で再実行 |
| 文書・例題・生成物 | CSV5/revisionと現行ownerを本文へ統合。README・release notes・client説明・parallel説明を整合。history/実験記録と、終了済み移行処理・中間build・重複生成物を区別 |

## 撤去・統合した実装と確認

cacheの `field_sha256` と旧 `source_field_sha256` report keyを撤去しました。
reportと保存provenanceは既存の `field_identity(field, actual_layout, coordinate_system)` を使い、値・単位/基底・実topology・座標・時計を一つに束縛します。
producerは `canonical_field_preprocessor_v5` です。layoutそのものを示す `layout_sha256` は異なる事実として保持します。
同じ定数場でもlayout座標・coordinate意味・clockが変わればidentityが変わることを公開producer経由で確認しました。

OS memory・環境・file hash/sizeを `tests/performance/process_memory.py`、
公開結果のrecord identityを `result_payload.py` へ移し、runner経由のprivate helper依存と重複bodyを撤去しました。
core、full、probe、manifestを含むsemanticの対象を明示し、encoding revisionを各使用reportへ記録します。
全frame/probeを含む各層の変更検出、次read前のrecord解放、意図的に保持するnegative controlを実公開payloadで確認しました。
大きいrecordでenumerateの前itemを残さず、追加のframe全量bufferや別結果形式を作っていません。

旧CLI名だけの拒否確認、旧times key・optional result flag・旧version値だけを守るfixtureを整理しました。
共用scheduleの重複1件を除き、現在必要なunknown-key/version、ID/時刻制約、必須motion、roster損傷の拒否は保持しています。
科学的なoracleやRNG goldenを新しい出力へ合わせて書き換えていません。

## 実行した確認

| 確認 | 実測 | 解釈 |
|---|---|---|
| verification + 公開scenarios | **1,366 passed / 1 skipped、691.83 s** | 最終sourceの全体実行。既存の不正scalar budget拒否試験のoverflow warning1件は抑制していない |
| skip理由の確認 | **13 passed / 1 skipped、2.64 s** | `test_result_integrity.py:175`、開いた元handleの置換をhostが拒否するため。数値成功や故障の隠蔽へ読み替えない |
| 外部COMSOL/gas-collision tools | **168 passed、74.79 s** | synthetic/独立式と追跡済み小型native XY参照。COMSOL license/model_dataset/新規native solve不要。native parityではない |
| 関連cache/形式/入力 | **89 passed、49.07 s** | productionは最終bytes。後に一般化した負例の最終形は全体suiteでも確認 |
| record包含・lifetime・現在CLI・運用fault | **14 passed、8.01 s** | 対象recordを落とす、前recordを保持する不正対照も検出 |
| 整理後のstrict input | **18 passed、2.19 s** | unknown schedule/output/version、required motion、table選択、roster損傷を確認 |
| lock/Ruff/type/import/complexity | 成功 | Ruff210 files、型error0、役割契約6 kept、固有禁止121組、全関数CC < 16。既存type warning170件は非表示集計 |
| [配布wheel](installed_wheel.json) | 四API、console/module、2 workers、finite/point contact、時間場が成功 | 70 Python filesとmetadata/READMEがsource/wheel/installedで一致 |
| [checkout不要workflow](installed_workflow.json) | 13 commands・5例題、自前static/time CSV、cache/surface、結果だけのconsumerが成功 | runtime-only別環境、空cwd、PYTHONPATHなし、checkout fixture importなし |
| [性能8経路](performance_summary.json) | 全8種類が小型条件で完了 | workload数・scope数・scenario数は別の単位。合算した標本数や全scale資格にはしない |

全体suiteは既存の短いNumba cacheを使用しました。数値ownerのbytesが不変であることと、新しいcache producerのPython経路を区別して記録しています。
型checkはproject設定範囲、import契約はcore/installed clientの依存方向、数学的精度は独立oracleの役割です。
一つの成功例・比較hash・担当完了だけを全体認定へ広げていません。

## ベンチマークの役割と新しい結果

exact argv、各入力・source・主要gate・参照・限界は[performance summary](performance_summary.json)と8 raw JSONが所有します。
共通digest encodingは `public_result_record_stream_v1` です。過去のreportのhashやsourceは付け替えません。

| family | 今回の条件・観測単位 |
|---|---|
| P06 | N32、8種類のproposal/event/output workload。trace/calibrationは別観測 |
| P09 | N32、fresh/warm × load/prepare/runの6観測。run2件のsemantic identityを照合 |
| P10 | N32、field/event/relaxation × cold/warmの6観測。各同一scenarioで照合。C03の解析解検証は別 |
| P14 | N64のsmoke8行、regular/P1/Q1・static/time・cross・output選択。全scale matrixではない |
| P14-U | N32、none/sampleのtimed2行、別のXY time/mesh・RZ refinement、profile。release完了flagはfalse |
| B03 | N32、4 scenario、base1/max3。XY/RZ並進pairとaxis restart。OU解析/ensemble資格は別 |
| P19-L | N32、global/local safe cohort pair。意図的に入力が異なるためcoreのみ比較、frames/probes要求なし |
| process | N32・64 macro・workers1/2・sample、各1回。全公開payload一致、target条件/failure0/child0 |

共有hostで別workspaceの処理と短いstatic/input確認が重なっています。速度優位・scaling・因果的regressionやportable SLAを認定しません。
初回P06のWindows長path cache失敗は、短いcacheへ変更してから測定しました。途中の未完P14や暫定runを正式結果へ混ぜていません。
正式P10中の3つの非依存test fixture変更は[実行source記録](performance/execution_source.json)へ残しています。
89の実依存file・入力builder/oracleは全正式測定を通じて不変です。変更した3 testの最終形は全体suiteで実行しています。

## 手動操作待ちの撤去と保持判断

[deletions.json](deletions.json)に28対象・530 files・30,490,146 bytesの用途・元hash・現存状況を記録しました。
[手動コマンド](manual_removal_commands.txt)は、検査済み絶対LiteralPathだけを列挙した一度限りのPowerShell入力です。
実行ポリシー変更・環境削除・動的path組立ては不要です。削除拒否を別toolや書換えで迂回していません。

対象は、重複のwheel展開copy・中間wheel・不要な生成例題run、終了済みsource文字列編集script、未適用draft、
原本と同一bytesの図copy、未採用説明図、旧offline report、偶発的な数値出力・空directoryです。
baseline/reviewed wheelは唯一の元source/配布identityとして保全しています。

保持するものと理由：

- 追跡済みnative観測、独立reference、監査・実験/実行記録は結果解釈と再検証の根拠です。開始時点の保全対象7,111 filesはbytes不変です。
- `model_dataset`、実行環境、linked Git worktree、別テーマのPDF/資産は今回の撤去対象に含めません。
- `old_code`はread-onlyの履歴資料で、現行のimport・実行・互換経路ではありません。
- IDなし外部CSV、限定的source-time診断、8性能runnerは、現在の利用・誤差判断・異なる測定質問に使われる機能です。
- 最終検索で残る外部plotterのrepeatable `--particle-id` は、native/saved CSVから複数IDの個別図を選ぶ現用optionです。通常viewのfocus selectorと用途が異なり、複数ID選択の現行CLI試験も保持します。
- 採用した3D/時間拡張の設計と、source固定の過去reviewを、未参照runtimeのように推定削除しません。

再開条件は、利用者による対象の手動削除です。完了連絡後、28対象の消失と保全wheel/参照のhashを確認し、記録・reportの未完表示を更新します。
新しい数値計算が必要になる変更ではありません。UIを含むreportの確認範囲は[別記録](report_verification.json)が所有します。
Linux solver suite、remote CI/push/Release、新規COMSOL計算、全scale/実験資格、XYZ/native3D実装は今回実行していません。

## 再実行する

独立solver directoryから、新規の出力先を使います。標準gateは[quality tooling](../../../quality_tooling_plan.md)、
測定の選択・commandは[performance README](../../tests/performance/README.md)、
配布確認は既存 `tests/release_smoke.py` と `tests/release_workflow.py` を使います。

```console
uv run --locked python -m pytest tests/verification tests/scenarios -q
uv run --locked python -m pytest tools/vv/comsol/tests tools/vv/gas_collision/tests -q
uv run --locked python scripts/check_documentation.py --scope all
```

[以前のC0/C1記録](../restructure_existing_2026_11_25/README.md)のsource hashや測定値は変更していません。
