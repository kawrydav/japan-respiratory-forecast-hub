# Target data / 実際の数値

The published numbers are not stored here. This command downloads them from the Japan Institute for Health Security (JIHS) and saves them as `target-data/time-series.csv` on your computer:

公表された数値はここには保存していません。次のコマンドで、国立健康危機管理研究機構(JIHS)からダウンロードし、お使いのコンピューターの `target-data/time-series.csv` に保存できます。

```
pip install -e .
python -m japanhub download
```

The first download takes a few minutes, because 2013 to 2017 come in one file per week. / 2013年から2017年は週ごとのファイルなので、初回は数分かかります。

| Column / 列 | |
|---|---|
| `target_end_date` | Sunday, the last day of the week / 週の最終日(日曜日) |
| `target` | As in the forecast files / 予測ファイルと同じ |
| `location`, `location_name` | Code and name / コードと名前 |
| `observation` | Reports per sentinel clinic / 定点当たり報告数 |

- Influenza from 2013, RSV from 2013, COVID-19 from 2023. / インフルエンザとRSウイルス感染症は2013年から、COVID-19は2023年から。
- RSV from 2013 to 2017 is an estimate: only the number of reports was published, so we divide it by the number of clinics in 2018. / 2013年から2017年のRSウイルス感染症は推定値です。報告数だけが公表されていたため、2018年の定点数で割っています。
- JIHS may revise its numbers later. / 数値は後日修正されることがあります。

Source / 出典: 国立健康危機管理研究機構 感染症情報提供サイト [感染症発生動向調査週報 速報データ](https://id-info.jihs.go.jp/surveillance/idwr/provisional/), [terms of use / 利用規約](https://id-info.jihs.go.jp/usage-contract.html)
