# 全50,000粒子の点アニメーションと2,000粒子の軌道表示

2026-11-27。ケースA/P各50,000粒子の既存実XYZ結果を表示し直した。元の物理条件・粒子数・数値計算・背景場は変更していない。

## 利用する図

[一覧](index.html)から両方の表示へ進める。HTMLは外部CDN・外部data fetchなしで、ファイル単体をChrome / Edgeで開ける。

1. [全50,000粒子・軌道線なし](all_particles_animation.html)：両caseの全IDを、全121保存時刻で間引かず描画する。
   青は現在activeの保存位置、橙は累積stuckの正確なterminal点、緑は累積escapedの正確なoutlet event点。
   緑は流出後の現在位置ではない。各時刻の3種類の合計・描画点数は常に50,000。
   灰線は粒子軌道ではなくジオメトリーのワイヤー。
2. [2,000粒子の軌道](trajectories_2000.html)：同じ50,000 IDから結果に依存せず選んだ固定2,000 IDをA/Pで共有する。
   初期表示250 µs、直近100 µsの線分を表示する。50/100/250 µsまたは全履歴に切り替えられる。
   通常軌道を薄く残し、指定したIDを両caseで紫に強調できる。表示だけが2,000で、元の計算は各50,000。

どちらも形状と実XYZを同じ長さ尺度で重ね、3D/XY/XZ/YZ切替、ドラッグ回転、ホイール拡大、Shift＋ドラッグ移動に対応する。
「発生源を拡大」「ウェハー上面」「全体に戻す」を用意した。初期spotの点が重なることは間引きではない。

[全粒子GIF](companions/all50000_particles_no_lines.gif)は全121コマ、100 ms/コマ、無限loop。
[100 µsの静止図](companions/all50000_particles_snapshot100us.png)と
[2,000 IDの静的軌道図](companions/trajectories2000_geometry.png)も保存した。
静的軌道図では全2,000 IDの有効線分と始点・終点を表示し、そのうち固定20 IDを見やすく強調している。

## 時計と保存状態の意味

保存clockは0–500 µsが10 µs間隔、0.6–5 msが100 µs間隔、6–30 msが1 ms間隔の121時刻。
HTMLは選んだ物理時間速度（既定250 µs/秒）に比例して進め、次の保存点までは同じ状態を保持する。
未保存の位置を補間していない。全粒子が約2 msまでに終端へ達するため、既定再生範囲は0–2 ms。
全30 msは時刻slider・再生範囲から確認できる。

GIFは全保存コマの順送りで、1コマ100 msが一定なので物理時間の再生速度は一定ではない。実保存時刻を各コマに表示している。
粒子線は、連続したactive保存位置同士だけを結び、記録wall event・欠測・停止以後で切る。
未保存の細かなBrownian経路・曲線flight・反射を復元した線ではない。

| 最終状態 | A | P |
|---|---:|---:|
| 全50,000：stuck / escaped | 43,055 / 6,945 | 43,269 / 6,731 |
| 選択2,000：stuck / escaped | 1,750 / 250 | 1,741 / 259 |

停止は計算上のterminal outcomeで、実adhesion・physical fluxの認定ではない。
位置だけfloat32 mmへ丸めて描画し、元のfloat64科学結果は保持している。

## 実行と確認

データ抽出はevidence/spot_ap_50000_2026_11_26/prepare_3d_view_data.py、HTMLは同directoryのsaved_3d_viewer_template.html、
GIF/静的図はbuild_static_companions.pyで作成した。matplotlib/Pillow/Playwrightは表示・確認時のtask overlayで、本体の依存・lockを変更していない。

[metadata.json](metadata.json)が元結果manifest hash、全clock、全2,000 ID、coverageを保持する。
[display_data.npz](display_data.npz)はPython用表示配列、各web_*.jsonはHTMLへinlineする圧縮配列。
全50,000版のweb配列はactiveのragged保存位置＋全terminal点で、省略せず全IDを再構成する。
独立担当が全121時刻の両caseについて展開後の位置・lifecycleとNPZのbitwise一致を確認した。

実行producerのbytesは[prepare_3d_view_data_executed.py](prepare_3d_view_data_executed.py)へ保全している。
そのSHAはmetadataのproducer_sha256と一致する。現行helperには実行後に未使用localの接頭辞だけを整理した変更があり、生成配列は変更していない。

[ブラウザー確認](browser_qa/browser_qa.json)は実Chromeの通常file://開きで実施した。
ネットワーク要求なし、JS/GLエラーなし、実WebGLのPOINTS draw50000/2000、点版の粒子線分0を確認した。
再生/停止、前後コマ、30 msへのseek、投影、回転/拡大/移動、形状表示、source/waferpreset、trail、focus、全軌道、390 px表示も確認した。
[初期再生の最終確認](browser_qa/browser_qa_final_init.json)では、軌道版の初期250 µsから再生が前へ進むことを確認した。
初期画面の時刻と内部再生時計の不一致は修正済み。

[静的・GIF確認](companions/static_receipt.json)は全121 GIF frame・100 ms/枚・loop、100 µs PNGと対応frameのpixel一致を含む。
production Python・project/lock計77ファイルは元計算後の固定mapと一致した。
図・データ・UIを独立レビューし、残る必須指摘はない。数値再計算・新しい収束認定・native parityの認定は行っていない。
