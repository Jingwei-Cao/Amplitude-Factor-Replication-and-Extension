"""计算月度 IC、分组收益和多空组合绩效。"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t


_GROUPS = ("G1", "G2", "G3", "G4", "G5", "LS")
_TIMING = ("date", "entry_date", "exit_date", "holding_month")
_MONTHLY = (*_TIMING, "factor", "ic", "rank_ic", "n_universe", "n_signal", "n_pairs",
            "n_missing", "signal_coverage", "pair_coverage")
_PORTFOLIOS = (*_TIMING, "factor", "group", "n_held", "n_missing_held", "gross", "net",
               "turnover", "fee_cost", "gross_nav", "net_nav", "blocked_buy_notional",
               "blocked_sell_notional", "unknown_buy_notional", "unknown_sell_notional")


def _numbers(values):
    """将序列转换为浮点数组。"""
    return pd.Series(values, copy=False).to_numpy(dtype=float, copy=False, na_value=np.nan)


def performance(returns, *, skip_leading=True):
    """用月收益率计算收益和风险指标。"""
    values = _numbers(returns)
    if skip_leading:
        observed = np.flatnonzero(np.isfinite(values))
        values = values[observed[0]:] if len(observed) else values[:0]
    n = len(values)
    observed = int(np.count_nonzero(np.isfinite(values)))
    result = dict.fromkeys(("annual_return", "annual_volatility", "sharpe", "max_drawdown",
                            "win_rate"), np.nan)
    result.update(months=n, observed_months=observed)
    if not n or observed != n:
        return result

    if n > 1:
        std = 0. if values.min() == values.max() else values.std(ddof=1)
        result["annual_volatility"] = std * np.sqrt(12.)
        if std > 0:
            result["sharpe"] = values.mean() * np.sqrt(12.) / std
    result["win_rate"] = float((values > 0).mean())
    if np.all(values >= -1):
        # 初始净值为 1
        wealth = np.r_[1., np.cumprod(1. + values)]
        result["annual_return"] = -1. if (values == -1).any() else np.expm1(np.log1p(values).mean() * 12.)
        result["max_drawdown"] = float(np.max(1. - wealth / np.maximum.accumulate(wealth)))
    return result


def ic_statistics(series):
    """统计 IC 均值、ICIR 和显著性。"""
    values = _numbers(series)
    valid = np.flatnonzero(np.isfinite(values))
    n = len(valid)
    result = dict.fromkeys(("mean", "std", "icir", "icir_ann", "t", "p", "hac_t", "hac_p"), np.nan)
    result.update(n_months=n, hac_lags=0)
    if not n:
        return result
    observed = values[valid]
    mean = observed.mean()
    result["mean"] = mean
    if n < 2:
        return result
    span = valid[-1] - valid[0] + 1
    lags = min(int(4 * (n / 100.) ** (2. / 9.)), span - 1)
    result["hac_lags"] = int(lags)
    std = 0. if observed.min() == observed.max() else observed.std(ddof=1)
    result["std"] = std
    if std == 0:
        return result
    ir = mean / std
    t_stat = ir * np.sqrt(n)
    result.update(icir=ir, icir_ann=ir * np.sqrt(12.), t=t_stat,
                  p=2. * student_t.sf(abs(t_stat), df=n-1))

    # 按自然月计算 Newey–West 标准误
    scores = np.zeros(span)
    scores[valid - valid[0]] = observed - mean
    meat = scores @ scores
    for lag in range(1, lags + 1):
        meat += 2. * (1. - lag / (lags + 1.)) * (scores[lag:] @ scores[:-lag])
    variance = meat / (n * (n - 1))
    if variance > 0:
        hac_t = mean / np.sqrt(variance)
        result.update(hac_t=hac_t, hac_p=2. * student_t.sf(abs(hac_t), df=n-1))
    return result


def ic_mean_shift(monthly_ic, post):
    """检验样本外与样本内的 IC 均值差异。"""
    joined = pd.concat([monthly_ic.rename("ic"), post.rename("post")], axis=1).dropna().sort_index()
    joined = joined.loc[np.isfinite(joined.ic)]
    periods = pd.DatetimeIndex(joined.index).to_period("M")
    n = len(joined)
    x = np.column_stack((np.ones(n), joined.post.to_numpy(dtype=float)))
    y = joined.ic.to_numpy(float)
    bread = np.linalg.inv(x.T @ x)
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    u = y-x @ coefficients
    calendar = pd.period_range(periods.min(), periods.max(), freq="M")
    score = np.zeros((len(calendar), 2))
    score[calendar.get_indexer(periods)] = x*u[:, None]
    lags = min(int(4*(n/100.)**(2./9.)), len(calendar)-1)
    meat = score.T @ score
    for lag in range(1, lags+1):
        cross = score[lag:].T @ score[:-lag]
        meat += (1-lag/(lags+1))*(cross+cross.T)
    se = np.sqrt(max(0., (bread @ meat @ bread)[1,1]*n/(n-2)))
    diff = coefficients[1]
    q = student_t.ppf(.975, df=n-2)
    return {"difference": diff, "se": se, "low": diff-q*se, "high": diff+q*se,
            "p": 2*student_t.sf(abs(diff/se), df=n-2) if se > 0 else np.nan,
            "lags": lags, "months": n}


def _correlation(x, y):
    """计算截面相关系数。"""
    x = x - x.mean()
    y = y - y.mean()
    value = (x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
    return float(np.clip(value, -1., 1.))


@dataclass
class _Month:
    """记录单月的股票、收益和交易状态。"""

    rows: slice
    timing: tuple
    codes: np.ndarray
    returns: np.ndarray
    buys: tuple | None
    sells: tuple | None


def _flag_masks(flags, rows, codes, universe_size):
    """标记交易受阻和状态未知的股票。"""
    if flags is None:
        return None
    states = np.full(universe_size, -1, dtype=np.int8)
    states[codes] = flags[rows]
    return np.flatnonzero(states == 1), np.flatnonzero(states == -1)


def _months(panel):
    """按信号日拆分月度截面。"""
    dates = pd.DatetimeIndex(panel.index.get_level_values("date"))
    starts = np.flatnonzero(~dates.duplicated())
    stamps = dates[starts]
    codes, universe = pd.factorize(panel.index.get_level_values("code"), sort=True)
    n_codes = len(universe)
    returns = _numbers(panel["next_ret"])
    flags = [panel[c].to_numpy(dtype=np.int8, na_value=-1) if c in panel else None
             for c in ("entry_blocked_buy", "entry_blocked_sell")]
    calendar = panel[["entry_date", "exit_date", "holding_month"]].iloc[starts]
    months = []
    bounds = np.r_[starts, len(panel)]
    for start, stop, date, metadata in zip(bounds[:-1], bounds[1:], stamps,
                                           calendar.itertuples(index=False, name=None)):
        entry, exit_date, holding_month = metadata
        entry, exit_date = pd.Timestamp(entry), pd.Timestamp(exit_date)
        rows = slice(start, stop)
        ids = codes[rows]
        buys, sells = (_flag_masks(f, rows, ids, n_codes) for f in flags)
        months.append(_Month(rows, (date, entry, exit_date, holding_month), ids, returns[rows], buys, sells))
    return months, n_codes


def _trades(target, previous, fee):
    """计算扣费后的资金比例、换手率和逐股交易额。"""
    scale = np.ones(len(target))
    delta = target - previous
    turnover = np.abs(delta).sum(axis=1)
    if fee == 0:
        return scale, turnover, delta
    scale[~np.isfinite(turnover)] = np.nan
    for _ in range(32):
        residual = scale + fee * turnover - 1.
        updating = np.isfinite(residual) & (np.abs(residual) > 8 * np.finfo(float).eps)
        if not updating.any():
            break
        slope = 1. + fee * (np.sign(delta[updating]) * target[updating]).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            proposed = scale[updating] - residual[updating] / slope
        scale[updating] = np.where((slope > 0) & (proposed > 0), proposed, np.nan)
        delta = scale[:, None] * target - previous
        turnover = np.abs(delta).sum(axis=1)
    else:
        raise ArithmeticError("扣费后的组合资金比例未收敛")
    return scale, turnover, delta


def _blocked_amounts(delta, masks, is_buy):
    """按买卖方向统计受阻及状态未知的委托金额。"""
    if masks is None:
        return np.full(6, np.nan), np.full(6, np.nan)
    sign = 1. if is_buy else -1.
    amounts = []
    for columns in masks:
        amount = np.maximum(sign * delta[:, columns], 0.).sum(axis=1)
        amount[~np.isfinite(delta[:, 0])] = np.nan
        amounts.append(amount)
    return amounts


def _holding_period(month, sorted_rows, previous, fee):
    """计算当期组合收益和期末持仓权重。"""
    n = len(sorted_rows)
    group = np.arange(n) * 5 // n
    ids = month.codes[sorted_rows]
    counts = np.bincount(group, minlength=5)
    target = np.zeros_like(previous)
    target[group, ids] = 1. / counts[group]
    target[5] = target[0] - target[4]
    scale, turnover, delta = _trades(target, previous, fee)
    blocked_buy, unknown_buy = _blocked_amounts(delta, month.buys, True)
    blocked_sell, unknown_sell = _blocked_amounts(delta, month.sells, False)

    labels = month.returns[sorted_rows]
    valued = np.isfinite(labels)
    labels = np.where(valued, labels, np.nan)
    missing = np.bincount(group[~valued], minlength=5)
    group_return = np.bincount(group, weights=labels, minlength=5) / counts
    gross = np.r_[group_return, group_return[0] - group_return[4]]
    net = scale * (1. + gross) - 1.
    # 按期末市值更新权重
    drift = np.zeros_like(target)
    gross_growth = 1. + gross
    with np.errstate(divide="ignore", invalid="ignore"):
        drift[group, ids] = target[group, ids] * (1. + labels) / gross_growth[group]
        outer = (group == 0) | (group == 4)
        drift[5, ids[outer]] = target[5, ids[outer]] * (1. + labels[outer]) / gross_growth[5]
    drift[~np.isfinite(gross_growth) | (gross_growth <= 0)] = np.nan
    return (drift, np.r_[counts, counts[0]+counts[4]], np.r_[missing, missing[0]+missing[4]],
            gross, net, turnover, 1.-scale, blocked_buy, blocked_sell, unknown_buy, unknown_sell)


def _evaluate_factor(factor, scores, months, n_codes, fee):
    """逐月计算单个因子的 IC 和组合收益。"""
    monthly_rows, portfolio_rows = [], []
    previous = np.zeros((6, n_codes))
    gross_nav, net_nav = np.ones(6), np.ones(6)
    started = False
    blanks = np.full(6, np.nan)
    zero_counts = np.zeros(6, dtype=int)
    for month in months:
        values = scores[month.rows]
        available = np.flatnonzero(np.isfinite(values))
        pairs = available[np.isfinite(month.returns[available])]
        n, n_pairs = len(available), len(pairs)
        x, y = values[pairs], month.returns[pairs]
        ic = rank_ic = np.nan
        if n_pairs >= 2 and x.min() != x.max() and y.min() != y.max():
            ic = _correlation(x, y)
            rank_ic = _correlation(rankdata(x), rankdata(y))
        common = (*month.timing, factor)
        monthly_rows.append((*common, ic, rank_ic, len(values), n, n_pairs, n - n_pairs,
                             n / len(values), n_pairs / n if n else np.nan))
        if n >= 5 and values[available].min() != values[available].max():
            # 因子值相同时按股票代码排序
            sorted_rows = available[np.lexsort((month.codes[available], values[available]))]
            (previous, held, missing, gross, net, turnover, cost, blocked_buy, blocked_sell,
             unknown_buy, unknown_sell) = _holding_period(month, sorted_rows, previous, fee)
            started = True
            gross_nav *= 1. + gross
            net_nav *= 1. + net
            reported_gross_nav, reported_net_nav = gross_nav, net_nav
        else:
            held = missing = zero_counts
            gross = net = turnover = cost = reported_gross_nav = reported_net_nav = blanks
            blocked_buy = blocked_sell = unknown_buy = unknown_sell = blanks
            if started:
                previous.fill(np.nan)
                gross_nav.fill(np.nan)
                net_nav.fill(np.nan)
        portfolio_rows.extend(
            (*common, *record) for record in zip(
                _GROUPS, held, missing, gross, net, turnover, cost, reported_gross_nav, reported_net_nav,
                blocked_buy, blocked_sell, unknown_buy, unknown_sell))
    return (pd.DataFrame(monthly_rows, columns=_MONTHLY),
            pd.DataFrame(portfolio_rows, columns=_PORTFOLIOS))


def _summary(factor, monthly, portfolios):
    """汇总 IC 和多空组合绩效。"""
    result = {"factor": factor, "sample_months": len(monthly)}
    for name in ("ic", "rank_ic"):
        stat = ic_statistics(monthly[name])
        result[f"{name}_mean"] = stat["mean"]
        result[f"{name}_std"] = stat["std"]
        result[f"{name}ir"] = stat["icir"]
        result[f"{name}ir_ann"] = stat["icir_ann"]
        for key in ("t", "p", "hac_t", "hac_p", "hac_lags"):
            result[f"{name}_{key}"] = stat[key]
        result["n_months" if name == "ic" else "rank_ic_months"] = stat["n_months"]
    spread = portfolios[portfolios["group"] == "LS"]
    active = np.flatnonzero(spread["n_held"].to_numpy() > 0)
    spread = spread.iloc[active[0]:] if len(active) else spread.iloc[:0]
    gross = performance(spread["gross"], skip_leading=False)
    net = performance(spread["net"], skip_leading=False)
    turnover = _numbers(spread["turnover"])
    result.update(gross_ann_return=gross["annual_return"], net_ann_return=net["annual_return"],
                  ann_vol=net["annual_volatility"], sharpe=net["sharpe"],
                  max_drawdown=net["max_drawdown"], win_rate=net["win_rate"],
                  return_months=net["months"], net_observed_months=net["observed_months"],
                  mean_turnover=turnover.mean() if len(turnover) else np.nan)
    return result


def evaluate(panel, factors, fee=0.003):
    """回测各因子，返回月度 IC、组合明细和绩效汇总。"""
    panel = panel.sort_index(level="date", sort_remaining=False)
    months, n_codes = _months(panel)
    monthly_tables, portfolio_tables, summary_rows = [], [], []
    for factor in pd.Series(factors).unique():
        monthly, portfolios = _evaluate_factor(factor, _numbers(panel[factor]), months, n_codes, fee)
        monthly_tables.append(monthly)
        portfolio_tables.append(portfolios)
        summary_rows.append(_summary(factor, monthly, portfolios))
    return (pd.concat(monthly_tables, ignore_index=True).sort_values("date", kind="stable", ignore_index=True),
            pd.concat(portfolio_tables, ignore_index=True).sort_values("date", kind="stable", ignore_index=True),
            pd.DataFrame(summary_rows))
