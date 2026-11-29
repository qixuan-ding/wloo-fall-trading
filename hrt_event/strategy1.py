"""Amount-aware headline strategy for the Algo Arena notebook."""
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

import sessions


SECTORS = (
    "Partners Financial Securities Advisors Asset Investments Capital Holdings",
    "Resources Power Fuels Renewables Energy Grid Industries",
    "Goods Stores Retail Brands Trading Marketplace Outlets Commerce",
    "Biosciences Therapeutics Biopharma Pharmaceuticals Sciences Biotech Genomics Diagnostics",
    "Devices Systems Software Labs Computing Solutions Networks Technologies Microchips",
)
SECTOR = {word: sector for sector in SECTORS for word in sector.split()}
AMOUNT = re.compile(r"\$[\d.]+[MB]|\d+%")


@lru_cache(maxsize=32768)
def parse(headline):
    issuer, suffix, body = headline.split(" ", 2)
    body = re.sub(r"^(?:Group |Co )", "", body)
    match = AMOUNT.search(body)
    words = AMOUNT.sub("NUM", body).split()
    length = 3 if words[:2] in (["sees", "NUM"], ["reports", "NUM"]) else 2
    template = " ".join(words[:length])
    if "addresses investor" in body:
        template = "addresses"
    elif "steps down" in body:
        template = "steps"
    return issuer, SECTOR.get(suffix), template, match.group() if match else ""


def fit_strategy1(train_ids=None):
    """Return predict(row). Supply actual session IDs to restrict the fit."""
    visible = sessions.get_ins_data()
    if train_ids is not None:
        visible = visible.loc[train_ids]
    bars = sessions.get_ins_full_bars()
    prices = bars.pivot(index="session", columns="bar_ix", values="close").loc[visible.index]
    log_prices = np.log(prices.to_numpy())
    returns = np.diff(log_prices, axis=1, prepend=0.0)
    baseline = returns[:, 1:].mean()
    news = sessions.get_ins_full_headlines()
    news = news[news.session.isin(visible.index) & (news.bar_ix < 79)]
    session_idx = visible.index.get_indexer(news.session)
    bar = news.bar_ix.to_numpy()
    labels = [parse(text)[2:] for text in news.headline]
    groups = pd.DataFrame(labels, columns=["template", "amount"])
    lag_returns = returns[session_idx[:, None], bar[:, None] + np.arange(13)] - baseline
    curves = pd.DataFrame(lag_returns).groupby(groups.template).mean()
    amplitudes = curves.loc[:, 1:9].mean(axis=1)
    counts = groups.template.value_counts().reindex(curves.index)
    kernel = np.clip((counts * amplitudes) @ curves / (counts * amplitudes**2).sum(), 0, 2)
    kernel = kernel.to_numpy()
    groups["impact"] = lag_returns[:, 1:10].mean(axis=1)
    stats = groups.groupby(["template", "amount"]).impact.agg(["sum", "count"])
    prior = stats.index.get_level_values("template").map(amplitudes).to_numpy()
    by_amount = ((stats["sum"] + 100 * prior) / (stats["count"] + 100)).to_dict()
    by_template = amplitudes.to_dict()

    def raw_forecast(row):
        # One row per issuer; columns cover both observed and forecast bars.
        paths = np.zeros((4, 60))
        issuer_slot = {}
        sectors = [None] * 4
        for bar, text in zip(row.headline_bars, row.headlines, strict=True):
            issuer, sector, template, amount = parse(text)
            slot = issuer_slot.setdefault(issuer, len(issuer_slot))
            sectors[slot] = sector
            amplitude = by_amount.get((template, amount), by_template.get(template, 0.0))
            end = min(bar + len(kernel), 60)
            paths[slot, bar:end] += amplitude * kernel[:end - bar]

        counts = Counter(s for s in sectors if s is not None)
        winners = {s for s in counts if counts[s] == max(counts.values())}
        q = np.array([float(s in winners) for s in sectors]) / max(len(winners), 1)
        paths *= ((0.2 + 0.8 * q) * 4 / 3.2)[:, None]
        # Each hypothesis gives one issuer extra influence.
        hypotheses = 0.625 * paths.sum(axis=0) + 1.5 * paths
        observed = np.diff(np.log(row.close), prepend=0.0)
        mean_range = float(np.mean(np.log(row.high) - np.log(row.low)))
        noise = max(0.5 * observed.std() + 0.33 * mean_range, 1e-12)
        errors = observed - hypotheses[:, :50]
        log_prob = np.log(q + 0.05) - np.sum(errors**2, axis=1) / (2 * noise**2)
        prob = np.exp(log_prob - log_prob.max())
        forecast = np.average(hypotheses[:, 50:60].sum(axis=1), weights=prob)
        return forecast, max(mean_range, 1e-12)

    forecasts, ranges = np.array([raw_forecast(row) for row in visible.itertuples()]).T
    center = forecasts.mean()
    median_range = np.median(ranges)
    adjusted = (forecasts - center) / (ranges / median_range)**1.5
    scale = max(2 * adjusted.std(), 1e-12)

    def predict(row):
        forecast, mean_range = raw_forecast(row)
        adjusted = (forecast - center) / (mean_range / median_range)**1.5
        return float(np.tanh(adjusted / scale))

    return predict
