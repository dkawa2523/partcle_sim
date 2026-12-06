# Numerical verification tests

数値の独立式・解析解・manufactured solution・収束・event geometryと、入力・保存・資源の性質を確認します。
`microcases.py`はC01～C10のcanonical入力と独立oracleを一時directoryへ生成し、対応する公開scenarioでも使います。
production packageはこのtest moduleや`expected.json`をimportしません。解析値の記録精度とmethod固有の受入差は別keyです。
event oracleの`boundary_events`は
完全logそのものではなく、boundary ordinalの振り直し、candidate list展開、law意味名への解決を行った
比較projectionです。resolved lawの列名は標準event logと同じ`law_id`です。release/failure行を含む
完全logではありません。COMSOL結果、旧solver、private helper
配置を正解にしません。
