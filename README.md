# Can you predict a stock? (experimental)

A learning experiment, not investment advice. Runs in the browser with no server.

- 16 Saudi companies (January 2020 to 15 January 2026) and 4 US companies (2000 to March 2013).
- The model learns how wide the likely price range should be 4, 12 and 26 weeks ahead. The centre is the last known price.
- Walk-forward: one version per year, each trained only on outcomes known before that year.
- Test on 2023-2025, 16 Saudi companies: the price stayed in the 80% range 82-85% of the time. The range is about as sharp as a simple volatility rule.
- GRU neural networks were tried and dropped: they did not beat "no change" on price and gave worse ranges on Saudi companies.
- Retrain: `pip install torch pandas arch bokeh_sampledata && cd training && python train.py historical_data.csv`, then copy the results into `weights.js` and `data.js`.

Saudi prices: *Saudi Stocks Prediction Data (Tadawul 2020-2026)* by abdulmalekx, Kaggle, Apache 2.0. Reduced to weekly; one wrong Maaden price corrected. US prices: Bokeh sample data.
