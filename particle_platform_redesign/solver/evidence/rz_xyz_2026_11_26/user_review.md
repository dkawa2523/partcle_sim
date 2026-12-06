# 静的RZ場・XYZ輸送の利用者視点レビュー

2026-11-26。実装担当から独立して公開入口と実画面を確認した。作業中の全体基盤に対する一括認定ではない。
このレビューはsolverのlocked uv project内で実行したもので、clean wheel・別環境・COMSOL比較の資格を代用しない。

## 確認した利用経路

`chamber-particles --help`、`init --help`、`inputs --help`、`source-generate/source-expand --help`、
`analyze/export/view --help`から入口と設定を確認した。通常のCLIを使い、private engineや旧readerを呼んでいない。
README、source-builderの完全な設定例、現行input/result形式へたどれることも通読した。

全ての新規確認用出力はsolverからの相対path
`.artifacts/rz_xyz_goal_2026_11_26/user_review/`に分離した。
実測値・出力先・最終viewer source hashは同directoryの`review_measurements.json`に保存した。

| 公開操作 | 実行と観測 |
|---|---|
| `init --example rz-xyz-charged` → `check` → `run` | 1粒子、20 macro、5 frames、壁event 1、failure 0 |
| `init --example rz-xyz-brownian` → `check` → `run` | 1粒子、20 macro、5 frames、failure 0。これはOU統計資格ではなく利用smoke |
| XYZ CSVを編集 → 通常`create` → `run` | `v2_m_s=0.05`を明示して別caseを作成。最終zが独立な定加速度式へ5.2042e-18 m以内で一致 |
| `inputs source-generate` → `create` → `run` | 方位0～π/2の体積人口から12粒子、12終端event、failure 0 |
| `inputs source-expand` → `create` → `run` | 12親を24子へ方位展開、24終端event、failure 0。重み総量を保持 |
| 元caseが参照できない状態で`analyze/export/view/inspect --verify` | 全て成功。contextだけでcohort、geometry、event、XYZ/RZ出力を利用できた |

分布生成はr=0.01～0.02 m、z=0～0.01 m、数密度10⁶/m³、実際の方位幅π/2を指定した。
`physical_particle_count`重み総量は独立積分
`(π/2)/2 * (0.02²-0.01²) * 0.01 * 10⁶ = 3π/4`
と一致し、生成・展開とも`2.3561944901923453`だった。12/24という計算粒子数と物理重み総量を混同していない。
方位展開の24子を独立な24親として扱っていない。

CSV変更の独立式は`z=z0+vz0*t+(3*e*1000/m)*t²/2`で、記録されたhit時刻を使ってsourceの第三速度成分と
固定電荷・軸電場の結線を確認した。COMSOLや既存出力に合わせた係数変更は行っていない。

主な実行コマンドは次のとおり。設定ファイルと全JSON出力は上記review directoryに現存する。
この記録は再利用済み出力を上書きする手順ではないため、再実行時は新しい出力名を使う。

```powershell
uv run --locked chamber-particles init .artifacts/rz_xyz_goal_2026_11_26/user_review/charged_case --example rz-xyz-charged --json
uv run --locked chamber-particles check .artifacts/rz_xyz_goal_2026_11_26/user_review/charged_case/case.yaml --json
uv run --locked chamber-particles run .artifacts/rz_xyz_goal_2026_11_26/user_review/charged_case/case.yaml -o .artifacts/rz_xyz_goal_2026_11_26/user_review/charged_result --json
uv run --locked chamber-particles create .artifacts/rz_xyz_goal_2026_11_26/user_review/charged_case/recipe.yaml -o .artifacts/rz_xyz_goal_2026_11_26/user_review/edited_case --json
uv run --locked chamber-particles inputs source-generate .artifacts/rz_xyz_goal_2026_11_26/user_review/generation.yaml -o .artifacts/rz_xyz_goal_2026_11_26/user_review/generated --json
uv run --locked chamber-particles create .artifacts/rz_xyz_goal_2026_11_26/user_review/generation_recipe.yaml -o .artifacts/rz_xyz_goal_2026_11_26/user_review/generated_case --json
uv run --locked chamber-particles inputs source-expand .artifacts/rz_xyz_goal_2026_11_26/user_review/expansion.yaml -o .artifacts/rz_xyz_goal_2026_11_26/user_review/expanded --json
uv run --locked chamber-particles create .artifacts/rz_xyz_goal_2026_11_26/user_review/expansion_recipe.yaml -o .artifacts/rz_xyz_goal_2026_11_26/user_review/expanded_case --json
```

case不要の確認では、自分のreview directory内の`charged_case/generated_case/expanded_case`を一時的に改名した。
絶対pathが同directory内にあることを検査して移動し、確認後に全て元の名前へ戻した。既存native・保存receipt・他担当のcaseは変更していない。

```powershell
uv run --locked chamber-particles analyze .artifacts/rz_xyz_goal_2026_11_26/user_review/generated_result --radial-bin-edges-m 0.01,0.015,0.02 --azimuth-bin-edges-rad 0,1.5707963267948966,3.141592653589793,6.283185307179586 --axial-bin-edges-m 0,0.005,0.01 --surface-boundary-ids 2 --flux-window-s 0,0.02 -o .artifacts/rz_xyz_goal_2026_11_26/user_review/generated_summary_case_absent.json --json
uv run --locked chamber-particles export .artifacts/rz_xyz_goal_2026_11_26/user_review/generated_result -o .artifacts/rz_xyz_goal_2026_11_26/user_review/generated_export_case_absent --surface-angular-sectors 12 --json
uv run --locked chamber-particles view .artifacts/rz_xyz_goal_2026_11_26/user_review/generated_result -o .artifacts/rz_xyz_goal_2026_11_26/user_review/generated_view_case_absent --detail --surface-angular-sectors 12 --json
uv run --locked chamber-particles inspect .artifacts/rz_xyz_goal_2026_11_26/user_review/generated_result --verify --json
```

## 実画面で見つけて修正した問題

Google Chromeをcomputer-useの`sky`から操作し、実HTMLをfile URLで開いて確認した。
初回の全32粒子流出caseでは「0 of 0 finite spatial particles (32 selected)」とだけ表示され、
何も計算されなかったように読めた。流出・失敗が最終spatial点から除外されるという説明が不足していた。

parentの指示に従い、通常clientの`visualization/xyz.py`だけを変更した。
選択cohortのlifecycle件数を明示し、active/stuck/heldかつvalid finiteな最終点だけがeligibleであること、
escaped/failed/pending/invalidによる除外件数、同packageの実boundary-event・保存trajectoryへのリンクを表示した。
新たな位置を推定せず、描画対象の選別・sampling・計算結果は変えていない。

保存RZ回転表示にはdisplay-onlyのheadingと実際の角度・copy数を明示した。
説明が増えても形状が画面外へ隠れないよう、header/footerの残りをcanvasへ割り当てるlocal layoutにした。
元のglobal UIや別のrendererは変更していない。

修正後に以下を実見した。

- `final_xyz_view/index.html`：32 selected、0 eligible、32 escaped、failure 0という説明が読め、全形状が表示される。
- ドラッグ回転が動作する。実eventリンクを開くと、外筒の32個の橙色escape markerとr/zのSI軸が見える。
- `final_rz_view/index.html`：1親、角度0/π/2、2表示copy、display onlyの説明を表示する。XYZ solveと誤読しない。
- XZボタンで投影が変わり、形状・保存点・copyの位置関係が保持される。
- 観察したChrome windowは833×697で、最終layoutは形状と説明を同時に表示した。別device/browserの網羅確認ではない。

スクリーンショットはtool返却画像を直接観察した。inspectionのために画像payloadを重複保存していない。
表示物は上記のHTML/SVGとして残した。

## 最終の確認範囲

変更fileは`src/chamber_particles_tools/visualization/xyz.py`と
`tests/verification/test_xyz_consumers.py`。sourceとtestの元のCRLFを保持した。
追加した公開consumer回帰は、XYZ例題をescape壁で実行し、1 selected・0 eligible・1 escapedという
真の結果を使って除外説明とeventリンクを確認する。数値失敗を消すための期待値変更はない。
UTF-8成果物をWindows localeで読む既存testも明示UTF-8へ合わせた。

最終関連testは**10 passed、8.94 s**。Ruff check/format check、全source complexity gateは成功。
実装fileのPyreflyは0 errorsだった。これは通常のproject gate外にある全testの型付けを追加認定するものではない。

最終viewer source SHA-256は
`5814aa16521416ac45a8dcc5504d6590d61d99ebd60141ee8fa6a3d59d22229b`。
parentへsource凍結を通知後はproductionを変更していない。

通読中に見つけたvisualization skillのschema5表記、READMEのCSV内basisという表現と三例の前者/後者表現はparentへ渡し、
現物でschema6への参照とrecipeのsource設定によるbasisの説明へ修正されたことを確認した。

今回の範囲で残る必須の利用上の不具合は確認していない。
clean wheelの外部directory利用、A/Pのnative比較、時間・確率経路の精度、性能、全体suiteの完了はparentの別の確認であり、
このユーザーレビューの成功へ合算しない。
