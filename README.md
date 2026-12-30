# Can you predict a stock? (experimental)

A learning experiment, not investment advice. Runs in the browser with no server.

- Model: a GRU that reads 26 weekly changes and estimates the price and an 80% range for 4, 12 and 26 weeks.
- Training: US stocks, indexes and oil up to 2009, tuned on 2009-2010. Aramco is never used in training.
- Result: about as good as "no change" on price. On Aramco, the range scored about 1-4% better than a simple volatility rule.
- Retrain: `pip install torch pandas arch bokeh_sampledata && cd training && python train.py`, then copy `weights.json` into `weights.js`.

Aramco prices: Lekia Nkpordee, *Saudi Aramco Stock Market Price*, Zenodo, https://doi.org/10.5281/zenodo.14782496, CC BY 4.0, reduced from daily to weekly.
