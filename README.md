# Japan Respiratory Forecast Hub / 日本の呼吸器感染症予測ハブ

[English](#english) | [日本語](#日本語)

## English

Weekly forecasts of influenza, COVID-19 and RSV in Japan and its 47 prefectures, up to three weeks ahead, with a range for each number. Every forecast is saved here before the numbers it predicts are published, so anyone can check later how good it was.

We found the format of the [CDC FluSight forecast hub](https://github.com/cdcepi/FluSight-forecast-hub) in the United States very useful for comparing different approaches and for testing our own, so we use the same layout here. Forecasts from other models are welcome.

This is a personal project. It is not connected to or endorsed by the Japan Institute for Health Security (JIHS), the CDC or any government. The forecasts are experimental and are not medical advice.

### What is forecast

New patients per sentinel clinic in a week (Monday to Sunday), as published by JIHS.

| `target` | Disease |
|---|---|
| `wk inc flu clinic rate` | Influenza |
| `wk inc covid clinic rate` | COVID-19 |
| `wk inc rsv clinic rate` | RSV |

`location` is `JP` for Japan or the prefecture's two-digit code, `01` (Hokkaido) to `47` (Okinawa): see [auxiliary-data/locations.csv](auxiliary-data/locations.csv).

### When

JIHS normally publishes a week's numbers on the Tuesday nine days after that week ends, at about 10:30 AM Japan time. Around holidays this can be earlier or later.

- **Deadline:** 11 PM Japan time on the next weekday (Monday to Friday) after the numbers are published, so normally Wednesday.
- **`reference_date`:** the Sunday two weeks after the end of the newest published week. Normally this is the Sunday of the week in which the forecast is made.
- **`horizon`:** -1 to 3 weeks from the reference date. Week -1 has already ended but is not published yet.

[auxiliary-data/rounds.csv](auxiliary-data/rounds.csv) lists every round with its publication date and deadline.

### Files

| Folder | Contents |
|---|---|
| `model-output/` | The forecasts, one file per model and round |
| `model-metadata/` | A description of each model |
| `hub-config/` | The rules in [hubverse](https://hubverse.io) format |
| `reports/` | How good the forecasts were |
| `target-data/` | How to download the published numbers |
| `auxiliary-data/` | Locations, rounds, and past lab tests from abroad used for training |
| `japanhub/` | The code of our model and of the weekly run |

A forecast file is named `model-output/team-model/YYYY-MM-DD-team-model.csv` and has the same columns as in FluSight: `reference_date`, `target`, `horizon`, `target_end_date`, `location`, `output_type` (`quantile`), `output_type_id` (the same 23 quantiles) and `value`.

### Taking part

1. **Register once:** open a pull request with a `model-metadata/team-model.yml` describing your model, for example based on [ours](model-metadata/kawrydav-blend.yml). List your GitHub user name under `designated_github_users`. A person looks at this.
2. **Send forecasts:** open a pull request with only your forecast file. You can send only some diseases, places or weeks. It is checked automatically and, if all is well, merged within a few minutes. Otherwise a comment tells you what to fix. You can replace your forecast until the deadline.

A forecast is merged automatically if it comes from a listed user, is for the open round, arrives before the deadline and passes the checks. To check a file yourself first, run `python -m japanhub validate`. Pull requests with code or other files are not accepted; for questions and ideas, please open an issue.

### Ensemble

As soon as at least two teams take part, the hub also publishes a combined forecast, `JapanHub-ensemble`: for each number, the median of the designated models, all with the same weight. In the US hubs, such a combination is usually among the best forecasts. It is made automatically around noon on the day after the deadline.

- Each team can include up to two models, by setting `designated_model: true` in their descriptions. They should use clearly different methods. Others are published but not counted.
- Numbers forecast by fewer than two teams are left out.

### Scores

When new numbers come out, a [weekly report](reports/README.md) shows how close the forecasts were. It uses the CDC FluSight hub's method: the weighted interval score, relative to a baseline. Only the prefectures are scored, not the total for Japan. The baseline, `JapanHub-baseline`, simply expects every number to stay the same, with a range based on past changes. It is calculated for the report and not stored here, because it contains the published numbers.

### Our model

`kawrydav-blend` uses boosted trees that learn how reports usually grow or fall, from all prefectures and the three diseases together. It takes into account recent growth, the national trend, the time of year and the days on which clinics are closed. Details are in [model-metadata/kawrydav-blend.yml](model-metadata/kawrydav-blend.yml).

At the end we make two adjustments, based on how the model missed in past weeks. COVID-19 forecasts are lowered by about 1% for the first week after the newest published one, up to 12% for the fifth, because COVID-19 has fallen by 40 to 46% a year since 2023 and the model expected too much. Flu ranges are made 20% wider. If COVID-19 stops falling, this correction will be wrong, so we will keep checking it.

For RSV in the prefectures, half of the forecast comes from a small neural network that learns from the same data and from lab tests abroad. In tests on the past two years this made the RSV error about 2 to 4% smaller. It did not reliably help for flu, COVID-19 or Japan as a whole, so it is not used there.

Our own model does not use pretrained, general-purpose forecasting models such as Amazon's Chronos, which anyone can run as they are. It is meant to come from our own combination of data and methods, trained on data about these diseases. This is a choice for our model only: other teams are welcome to send forecasts from any kind of model.

We tested it on past weeks it had not learned from. This is its average error (weighted interval score, prefectures, one to four weeks after the newest published week) compared with a simple forecast of "the same as now", also with ranges. The table is from before the two adjustments:

| | Sep 2024 – Aug 2025 | Sep 2025 – Aug 2026 | Sep – Dec 2026 |
|---|---|---|---|
| Influenza (September to May) | -35% | -42% | -15% |
| COVID-19 | -26% | -37% | -10% |
| RSV | -26% | -19% | -8% |

We chose the model with the help of these same periods, so real forecasts will probably do somewhat worse. Its ranges are also a little too narrow: the 80% ranges contained 66% to 82% of the numbers before the adjustments.

**Changes:** the first forecast (reference date 2027-01-03) was made on December 28, 2026 and replaced the same day, before its deadline and before any new numbers were published, to include the two adjustments. The earlier version is in the git history.

**How each of our forecasts was made** is kept in `auxiliary-data/records/`, one file per forecast (`japanhub/record.py`, since December 29, 2026): the version of the code,
all settings, the software versions, fingerprints (SHA-256) of the forecast and of the downloaded inputs, and what the job printed, such as whether
the neural network was used. The inputs themselves are not copied there.

### Run it yourself

```
pip install -e ".[dev]"
python -m japanhub download    # save the published numbers to target-data/time-series.csv
python -m japanhub weekly      # make a forecast if new numbers are out
python -m japanhub ensemble    # combine the teams' forecasts, on the day after a deadline
python -m japanhub score       # write the report on past forecasts
python -m japanhub validate    # check all files
```

### Sources and licenses

- **Reports per clinic:** Japan Institute for Health Security, [Infectious Diseases Weekly Report, provisional data](https://id-info.jihs.go.jp/surveillance/idwr/provisional/). The forecasts are our own work, made by processing these data. The data are not stored here, because the [terms of use](https://id-info.jihs.go.jp/usage-contract.html) are not fully clear to us on sharing modified copies.
- **Past flu tests abroad** (`auxiliary-data/abroad-flu.csv`, percent positive): US regions from the CDC (FluView, public domain). European countries: dataset provided by ECDC based on data provided by public health authorities, scientific institutes or health care providers in the relevant reporting countries and/or by WHO ([source](https://github.com/EU-ECDC/Respiratory_viruses_weekly_data)). We left out weeks with under 20 tests and countries with under 100 weeks.
- **Past COVID-19 and RSV tests abroad** (`auxiliary-data/abroad-covid-rsv.csv`, percent positive): US regions from the CDC (NREVSS, public domain) and, for COVID-19, European countries from the same ECDC source. We left out weeks with under 50 tests, sudden jumps, and countries with under 100 weeks or typically under 300 tests a week.
- **Our forecasts:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). **Code:** [MIT License](LICENSE). `hub-config/model-metadata-schema.json` is adapted from the CDC FluSight hub (MIT license).

Contact: David Kawrykow, kawrydav@gmail.com

---

## 日本語

日本全国と47都道府県のインフルエンザ、新型コロナウイルス感染症(COVID-19)、RSウイルス感染症について、最大3週間先までの予測を毎週公開します。それぞれの値に予測の幅も付けます。予測は実際の数値が公表される前にここに保存するので、どのくらい当たったかを後から誰でも確認できます。

米国CDCの [FluSight予測ハブ](https://github.com/cdcepi/FluSight-forecast-hub) の形式は、さまざまな手法を比較し、私たち自身の手法を試すうえでとても役に立ちました。そのため、ここでも同じ構成を使っています。ほかのモデルによる予測の参加も歓迎します。

これは個人のプロジェクトです。国立健康危機管理研究機構(JIHS)、CDC、各国政府とは関係がなく、承認も受けていません。予測は試験的なもので、医学的な助言ではありません。

### 予測するもの

JIHSが公表する、1週間(月曜日から日曜日)の定点当たり報告数です。

| `target` | 疾患 |
|---|---|
| `wk inc flu clinic rate` | インフルエンザ |
| `wk inc covid clinic rate` | COVID-19 |
| `wk inc rsv clinic rate` | RSウイルス感染症 |

`location` は、全国が `JP`、都道府県が2桁のコード `01`(北海道)から `47`(沖縄県)です。[auxiliary-data/locations.csv](auxiliary-data/locations.csv) をご覧ください。

### 予定

JIHSは通常、週が終わった9日後の火曜日、午前10時30分ごろにその週の数値を公表します。祝日の前後は早まったり遅れたりします。

- **締め切り:** 数値が公表された次の平日(月曜日から金曜日)の午後11時(日本時間)。通常は水曜日です。
- **`reference_date`(基準日):** 公表された最新の週の最終日から2週間後の日曜日。通常は、予測を行う週の日曜日です。
- **`horizon`:** 基準日から見て-1週から3週先まで。-1週は、すでに終わったものの、まだ公表されていない週です。

各回の公表日と締め切りは [auxiliary-data/rounds.csv](auxiliary-data/rounds.csv) にあります。

### ファイル

| フォルダー | 内容 |
|---|---|
| `model-output/` | 予測(モデルと回ごとに1ファイル) |
| `model-metadata/` | 各モデルの説明 |
| `hub-config/` | [hubverse](https://hubverse.io) 形式の規則 |
| `reports/` | 予測の成績 |
| `target-data/` | 公表された数値のダウンロード方法 |
| `auxiliary-data/` | 地域、各回の日程、学習に使う海外の過去の検査データ |
| `japanhub/` | 私たちのモデルと毎週の実行のコード |

予測ファイルの名前は `model-output/team-model/YYYY-MM-DD-team-model.csv` です。列はFluSightと同じで、`reference_date`、`target`、`horizon`、`target_end_date`、`location`、`output_type`(`quantile`)、`output_type_id`(同じ23個の分位点)、`value` です。

### 参加方法

1. **初回のみ登録:** モデルの説明ファイル `model-metadata/team-model.yml` をプルリクエストで送ってください([私たちの例](model-metadata/kawrydav-blend.yml))。`designated_github_users` にGitHubのユーザー名を記入してください。登録は管理者が確認します。
2. **予測の提出:** 予測ファイルだけのプルリクエストを送ってください。一部の疾患、地域、週だけでもかまいません。自動で確認し、問題がなければ数分以内にマージします。問題があれば、修正点をコメントでお知らせします。締め切りまでは差し替えることができます。

登録済みのユーザーが、受付中の回の予測を締め切り前に送り、確認で問題がなければ、自動でマージします。送る前に `python -m japanhub validate` でご自身でも確認できます。コードやその他のファイルのプルリクエストは受け付けていません。質問や提案はIssueでお知らせください。

### アンサンブル予測

2チーム以上が参加した回からは、各チームの予測をまとめた `JapanHub-ensemble` も公開します。それぞれの値について、対象となるモデルをすべて同じ重みで扱い、その中央値をとります。米国のハブでは、このようにまとめた予測がたいてい上位に入ります。締め切り翌日の正午ごろに自動で作成します。

- 各チームが含められるモデルは2つまでです。モデルの説明ファイルで `designated_model: true` としてください。2つの場合は、手法がはっきり異なるものにしてください。そのほかのモデルも公開しますが、アンサンブルには含めません。
- 予測したチームが2つ未満の値は含めません。

### 成績

新しい数値が公表されると、予測がどのくらい当たったかを[毎週の報告](reports/README.md)で公開します。米国CDCのFluSightハブと同じ方法で、重み付き区間スコアをベースラインと比べます。評価の対象は都道府県で、全国の値は含みません。ベースライン `JapanHub-baseline` は、値が今のまま変わらないとする単純な予測で、過去の変動に基づく幅を付けています。公表された数値を含むため、報告のためだけに計算し、ここには保存していません。

### 私たちのモデル

`kawrydav-blend` は、報告数がふだんどのように増減するかを、全都道府県と3つの疾患のデータからまとめて学習する決定木のモデルです。最近の増減、全国の動き、季節、医療機関の休診日を考慮します。詳しくは [model-metadata/kawrydav-blend.yml](model-metadata/kawrydav-blend.yml) をご覧ください(英語)。

最後に、過去の予測の外れ方に基づいて2つの調整をします。COVID-19は2023年以降、毎年40~46%減っており、モデルの予測は高すぎる傾向がありました。そのため、COVID-19の予測を、公表された最新の週の1週間後で約1%、5週間後で約12%下げます。また、インフルエンザの予測の幅を20%広げます。COVID-19の減少が止まればこの調整は合わなくなるため、今後も確認を続けます。

都道府県のRSウイルス感染症の予測は、半分を小さなニューラルネットワークで作っています。このネットワークは、同じデータと海外の検査データから学習します。過去2年間のテストでは、RSウイルス感染症の予測誤差が約2~4%小さくなりました。インフルエンザ、COVID-19、全国の予測では安定した改善がなかったため、使っていません。

私たちのモデルでは、AmazonのChronosのような、誰でもそのまま使える汎用の学習済み予測モデルは使いません。データと手法を自分たちで組み合わせ、これらの疾患に関するデータで学習させたモデルにするためです。これは私たちのモデルだけの方針で、ほかのチームはどのような種類のモデルでも参加できます。

学習に使っていない過去の週で試しました。次の表は、「今と同じ」とする単純な予測(幅付き)と比べた平均誤差です(重み付き区間スコア、都道府県、公表された最新の週の1から4週間後)。表は2つの調整を加える前の結果です。

| | 2024年9月~2025年8月 | 2025年9月~2026年8月 | 2026年9月~12月 |
|---|---|---|---|
| インフルエンザ(9月から5月) | -35% | -42% | -15% |
| COVID-19 | -26% | -37% | -10% |
| RSウイルス感染症 | -26% | -19% | -8% |

モデルを選ぶ際にも同じ期間を使ったため、実際の予測の成績はこれよりいくらか悪くなると思われます。また、予測の幅はやや狭すぎます。調整前の80%の幅に入った数値は66%から82%でした。

**変更の記録:** 最初の予測(基準日2027-01-03)は2026年12月28日に作成し、2つの調整を加えるため、同じ日に差し替えました。締め切り前で、新しい数値もまだ公表されていませんでした。以前の版はgitの履歴にあります。

私たちの各予測がどのように作られたかは `auxiliary-data/records/` に記録しています（コードの版、設定、ソフトウェアの版、入力データのハッシュ値、実行時の出力）。入力データそのものは含みません。

### 自分で実行する

```
pip install -e ".[dev]"
python -m japanhub download    # 公表された数値を target-data/time-series.csv に保存
python -m japanhub weekly      # 新しい数値が公表されていれば予測を作成
python -m japanhub ensemble    # 締め切りの翌日に、各チームの予測をまとめる
python -m japanhub score       # 過去の予測の成績をまとめる
python -m japanhub validate    # すべてのファイルを確認
```

### 出典とライセンス

- **定点当たり報告数:** 出典:国立健康危機管理研究機構 感染症情報提供サイト [感染症発生動向調査週報 速報データ](https://id-info.jihs.go.jp/surveillance/idwr/provisional/)。予測は、このデータを加工して私たちが独自に作成したものです。加工したデータの共有について[利用規約](https://id-info.jihs.go.jp/usage-contract.html)に判断の難しい点があるため、データ自体はここに保存していません。
- **海外の過去のインフルエンザ検査**(`auxiliary-data/abroad-flu.csv`、陽性率): 米国の地域はCDC(FluView、パブリックドメイン)。欧州各国は、各国の公衆衛生当局、研究機関、医療機関やWHOのデータに基づいてECDCが提供するデータセットです([出典](https://github.com/EU-ECDC/Respiratory_viruses_weekly_data))。検査数が20件未満の週と、データが100週未満の国は除いています。
- **海外の過去のCOVID-19とRSウイルスの検査**(`auxiliary-data/abroad-covid-rsv.csv`、陽性率): 米国の地域はCDC(NREVSS、パブリックドメイン)、COVID-19の欧州各国は上と同じECDCのデータです。検査数が50件未満の週、急に大きく変わった値、データが100週未満または検査数が通常週300件未満の国は除いています。
- **私たちの予測:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja)。**コード:** [MITライセンス](LICENSE)。`hub-config/model-metadata-schema.json` はCDCのFluSightハブ(MITライセンス)のものを基にしています。

連絡先: David Kawrykow, kawrydav@gmail.com
