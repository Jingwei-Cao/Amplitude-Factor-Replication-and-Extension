"""计算振幅因子、换手率因子及其扩展。"""
import numpy as np
import pandas as pd


STYLE_EXPOSURES = ['size', 'momentum', 'style_vol', 'liquidity', 'market_beta']


def _divide(numerator, denominator, usable):
    """计算比值，无效位置留空。"""
    return np.divide(numerator, denominator, out=np.full(denominator.shape, np.nan), where=usable)


def _price_order(close, valid):
    """按个股收盘价升序排列。"""
    return np.argsort(np.where(valid, close, np.inf), axis=0, kind='stable')


def _slice_means(values, valid, order, percentages, min_days):
    """计算全窗口及高低价两端的均值。"""
    counts = valid.sum(axis=0)
    usable = counts >= min_days
    whole = _divide(np.sum(values, axis=0, where=valid), counts, usable)

    ranked_values = np.take_along_axis(np.where(valid, values, 0.), order, axis=0)
    zero_row = np.zeros((1, len(counts)))
    prefix_sum = np.concatenate([zero_row, ranked_values.cumsum(axis=0)])
    suffix_sum = np.concatenate([ranked_values[::-1].cumsum(axis=0)[::-1], zero_row])
    stock_columns = np.arange(len(counts))

    ends = {}
    for pct in percentages:
        if pct == 100:
            ends[pct] = whole, whole
            continue

        # 两端各取 k 天，向上取整
        k = (counts * pct + 99) // 100
        low_sum = prefix_sum[k, stock_columns]
        high_sum = suffix_sum[counts - k, stock_columns]
        ends[pct] = _divide(high_sum, k, usable), _divide(low_sum, k, usable)
    return counts, whole, ends


def _sample_volatility(returns, valid, min_days):
    """计算日收益率的样本标准差。"""
    finite = valid & np.isfinite(returns)
    n = finite.sum(axis=0)
    mean = _divide(np.sum(returns, axis=0, where=finite), n, n >= min_days)
    deviations = np.subtract(returns, mean, out=np.zeros_like(returns), where=finite)
    return np.sqrt(_divide((deviations ** 2).sum(axis=0), n - 1, (n >= min_days) & (n > 1)))


def compute_factors(wide, codes, cfg, *, full=True):
    """计算月末各股票的因子值。"""
    params = cfg['factor']
    window, min_days = params['window'], params['min_days']
    core_pct = params['core_pct']
    windows = sorted(set(params['windows'])) if full else []
    ideal_pcts = sorted(set(params['ideal_lambdas']) | {core_pct}) if full else [core_pct]
    pcts = sorted(set(params['lambdas']) | set(ideal_pcts) | {20, 100}) if full else sorted({20, core_pct})
    lookback = max([window, *windows])
    index = pd.Index(codes, name='code')
    close, high, low, returns, turn = (
        wide[k][-lookback:] for k in ['close', 'high', 'low', 'ret', 'turn']
    )
    valid = wide['valid'][-lookback:]

    quoted = valid & np.isfinite(close)
    amp_valid = quoted & np.isfinite(high) & np.isfinite(low) & (low > 0)
    amp = np.divide(high, low, out=np.full_like(high, np.nan), where=amp_valid) - 1
    amp_valid &= np.isfinite(amp)
    base = slice(-window, None)
    usable = amp_valid[base]
    order = _price_order(close[base], usable)
    counts, amplitude, ends = _slice_means(amp[base], usable, order, pcts, min_days)
    max_high = np.max(high[base], axis=0, initial=-np.inf, where=usable)
    min_low = np.min(low[base], axis=0, initial=np.inf, where=usable)

    turn_ok = quoted[base] & np.isfinite(turn[base])
    turn_order = order if np.array_equal(usable, turn_ok) else _price_order(close[base], turn_ok)
    _, turnover, turn_ends = _slice_means(turn[base], turn_ok, turn_order, ideal_pcts, min_days)
    columns = {
        'effective_days': counts, 'volatility': _sample_volatility(returns[base], valid[base], min_days),
        'amplitude': amplitude, 'range_amplitude': _divide(max_high, min_low, counts >= min_days) - 1,
        'turnover': turnover,
    }
    for pct, (top, bottom) in ends.items():
        columns[f'high_{pct}'] = top
        columns[f'low_{pct}'] = bottom
        if full or pct == core_pct:
            columns[f'ideal_{pct}'] = top - bottom
    for pct, (top, bottom) in turn_ends.items():
        columns[f'turn_high_{pct}'] = top
        columns[f'turn_low_{pct}'] = bottom
        columns[f'turn_ideal_{pct}'] = top - bottom
    # 按新窗口重新排序
    for n in windows:
        if n == window:
            columns[f'ideal_N{n}'] = columns[f'ideal_{core_pct}']
            continue
        selected = amp_valid[-n:]
        rank = _price_order(close[-n:], selected)
        _, _, sliced = _slice_means(amp[-n:], selected, rank, [core_pct], min_days)
        top, bottom = sliced[core_pct]
        columns[f'high_N{n}'] = top
        columns[f'low_N{n}'] = bottom
        columns[f'ideal_N{n}'] = top - bottom
    return pd.DataFrame(columns, index=index)


def _rolling_beta(panel, window, high_col, low_col):
    """滚动估计高价振幅对低价振幅的回归系数。"""
    dates = pd.DatetimeIndex(panel.index.get_level_values('date').unique(), name='date').sort_values()
    months = dates.to_period('M')
    positions = panel.groupby(level='date', sort=False).indices
    pairs = panel[[high_col, low_col]].to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(pairs).all(axis=1)
    groups = []
    for date in dates:
        pos = positions[date]
        groups.append(pairs[pos[finite[pos]]])

    rows = []
    for i, month in enumerate(months):
        first = months.searchsorted(month - window)
        observed = [j for j in range(first, i) if len(groups[j])]
        n_obs = sum(len(groups[j]) for j in observed)
        beta = np.nan
        if len(observed) == window and n_obs >= 2:
            y, x = np.concatenate([groups[j] for j in observed]).T
            if x.min() < x.max():
                x = x - x.mean()
                y = y - y.mean()
                beta = np.sum(x * y) / np.sum(x * x)
        rows.append((beta, n_obs, len(observed),
                     dates[observed[0]] if observed else pd.NaT,
                     dates[observed[-1]] if observed else pd.NaT))
    return pd.DataFrame(rows, index=dates, columns=['diff_beta', 'n_obs', 'n_months',
                                                     'train_start', 'train_end'])


def inertial_ideal_amplitude(factor, omega=0.75):
    """逐股对理想振幅或理想换手率做指数平滑。"""
    dates = pd.DatetimeIndex(factor.index.get_level_values('date').unique(), name='date').sort_values()
    months = dates.to_period('M')
    calendar = pd.period_range(months.min(), months.max(), freq='M')
    wide = factor.unstack('code').reindex(dates)
    wide.index = months
    # 补齐自然月，断档后重新初始化
    wide = wide.reindex(calendar)
    values = wide.to_numpy(dtype=float)
    inertial = np.full_like(values, np.nan)
    state = np.full(values.shape[1], np.nan)
    for i, current in enumerate(values):
        state = np.where(np.isnan(state), current, (1-omega)*state + omega*current)
        inertial[i] = state
    result = pd.DataFrame(inertial, index=calendar, columns=wide.columns).loc[months]
    result.index = dates
    return result.stack(future_stack=True).reindex(factor.index).rename(factor.name)


def add_extensions(panel, cfg, *, prefix='', suffix='25'):
    """构造修正和惯性两类扩展因子。"""
    high_col, low_col = f'{prefix}high_{suffix}', f'{prefix}low_{suffix}'
    params = cfg['extensions']
    months = params['beta_months']
    history = _rolling_beta(panel, months, high_col, low_col)
    history['beta_fallback'] = ~np.isfinite(history['diff_beta'])
    history.loc[history['beta_fallback'], 'diff_beta'] = 1.
    beta_factor = f'beta{months}'
    ext = pd.DataFrame(index=panel.index, columns=[beta_factor, 'ema'], dtype=float)
    signal_dates = panel.index.get_level_values('date')
    coefficient = history.diff_beta.reindex(signal_dates).to_numpy()
    high = panel[high_col].where(np.isfinite(panel[high_col]))
    low = panel[low_col].where(np.isfinite(panel[low_col]))
    ext[beta_factor] = high - coefficient * low
    raw = high - low
    ext['ema'] = inertial_ideal_amplitude(raw, omega=params['omega'])
    return ext, history


def neutralize_factors(panel, columns):
    """按月做行业风格中性化，返回回归残差。"""
    columns = list(columns)
    residuals = np.full((len(panel), len(columns)), np.nan)
    for positions in panel.groupby(level='date', sort=False).indices.values():
        month = panel.iloc[positions]
        industry = month.industry.astype('string').str.strip()
        sectors = pd.factorize(industry.mask(industry.eq('')))[0]
        style = month[STYLE_EXPOSURES].to_numpy(dtype=float, na_value=np.nan)
        y = month[columns].to_numpy(dtype=float, na_value=np.nan)
        exposed = (sectors >= 0) & np.isfinite(style).all(axis=1)
        valid = exposed[:, None] & np.isfinite(y)
        same_sample = {}
        for col, usable in enumerate(valid.T):
            same_sample.setdefault(usable.tobytes(), []).append(col)
        for cols in same_sample.values():
            keep = valid[:, cols[0]]
            if not keep.any():
                continue
            values = np.column_stack([style[keep], y[np.ix_(keep, cols)]])
            means = pd.DataFrame(values).groupby(sectors[keep], sort=False).transform('mean')
            centered = values - means.to_numpy()
            x = centered[:, :len(STYLE_EXPOSURES)]
            targets = centered[:, len(STYLE_EXPOSURES):]
            # 按列缩放风格变量
            scale = np.linalg.norm(x, axis=0)
            x = x / np.where(scale > 0, scale, 1.)
            slopes = np.linalg.lstsq(x, targets, rcond=None)[0]
            residuals[np.ix_(positions[keep], cols)] = targets - x @ slopes
    return pd.DataFrame(residuals, index=panel.index, columns=[f'neutral_{c}' for c in columns])
