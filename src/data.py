"""读取行情，构建股票池和持有期收益。"""
from __future__ import annotations

import numpy as np
import pandas as pd


# 各表的日期列和业务键
_TABLES = {
    "bars": ("trade_date", ("security_id", "trade_date")),
    "security_master": ("list_date", ("security_id",)),
    "trade_calendar": ("calendar_date", ("calendar_date",)),
    "adj_factors": ("ex_date", ("security_id", "ex_date")),
    "industry": ("snap_date", ("security_id", "snap_date")),
    "index_daily": ("trade_date", ("baostock_code", "trade_date")),
    "etf_daily": ("trade_date", ("symbol", "trade_date")),
}


def _quoted(identifier):
    """转义 SQL 表名和列名。"""
    return '"' + identifier.replace('"', '""') + '"'


def audit_database(con):
    """统计各表的日期范围、缺失率和重复记录。"""
    fields = con.execute("""
        SELECT table_name, column_name, data_type, is_nullable, ordinal_position
        FROM information_schema.columns WHERE table_schema='main'
        ORDER BY table_name, ordinal_position
    """).df()
    constraints = con.execute("""
        SELECT table_name, constraint_type, constraint_text, constraint_column_names
        FROM duckdb_constraints() WHERE schema_name='main'
    """).fetchall()
    schema, coverage = [], []
    for table, (date_col, keys) in _TABLES.items():
        cols = fields.loc[fields.table_name.eq(table)]
        fieldnames = cols.column_name.tolist()
        nulls = [f'count(*) - count({_quoted(name)})' for name in fieldnames]
        date_cols = cols.loc[cols.data_type.eq("DATE"), "column_name"].tolist()
        dates = [f'{fn}({_quoted(name)})' for name in date_cols for fn in ("min", "max")]
        null_key = " OR ".join(f"{_quoted(k)} IS NULL" for k in keys)
        blank = "count(*) FILTER (WHERE trim(industry)='')" if table == "industry" else "0"
        exprs = ["count(*)", f"count(*) FILTER (WHERE {null_key})", blank, *nulls, *dates]
        vals = con.execute(f"SELECT {', '.join(exprs)} FROM {_quoted(table)}").fetchone()
        n, bad_key, blanks = vals[:3]
        missing = dict(zip(fieldnames, vals[3:3 + len(fieldnames)]))
        range_values = vals[3 + len(fieldnames):]
        ranges = {name: range_values[2*i:2*i+2] for i, name in enumerate(date_cols)}
        date_min, date_max = ranges[date_col]
        # 按证券统计不重复的交易日期
        if len(keys) == 2 and n and date_min is not None:
            span = (date_max - date_min).days
            distinct = con.execute(f"""
                SELECT sum(bit_count(day_bits)) FROM (
                    SELECT bitstring_agg(coalesce(date_diff('day', ?::date, {_quoted(date_col)})::int,
                           {span + 1}), 0, {span + 1}) AS day_bits
                    FROM {_quoted(table)} GROUP BY {_quoted(keys[0])})
            """, [date_min]).fetchone()[0]
        else:
            key_expr = ", ".join(_quoted(k) for k in keys)
            distinct = con.execute(f'SELECT count(DISTINCT row({key_expr})) FROM {_quoted(table)}').fetchone()[0]
        declared = [(kind, desc, names) for t, kind, desc, names in constraints if t == table]
        key_constraints = [(kind, desc, names) for kind, desc, names in declared
                           if kind in ("PRIMARY KEY", "UNIQUE")]
        coverage.append({
            "table_name": table, "row_count": n, "business_key": ", ".join(keys),
            "distinct_keys": int(distinct), "duplicate_rows": n - int(distinct),
            "null_key_rows": bad_key, "business_key_unique": int(distinct) == n and not bad_key,
            "declared_keys": " | ".join(d for _, d, _ in key_constraints),
            "declared_constraints": " | ".join(d for _, d, _ in declared),
            "date_column": date_col, "date_min": pd.Timestamp(date_min), "date_max": pd.Timestamp(date_max),
            "empty_industry": blanks if table == "industry" else pd.NA,
        })
        for row in cols.itertuples(index=False):
            lo, hi = ranges.get(row.column_name, (None, None))
            schema.append({
                **row._asdict(), "declared_key": " | ".join(kind for kind, _, names in key_constraints
                                                           if row.column_name in names),
                "business_key": row.column_name in keys, "row_count": n,
                "null_count": missing[row.column_name],
                "null_rate": missing[row.column_name] / n if n else np.nan,
                "date_min": pd.Timestamp(lo), "date_max": pd.Timestamp(hi),
            })
    return pd.DataFrame(schema), pd.DataFrame(coverage)


def _calendar(con):
    """读取交易日历和截止日期。"""
    cal = con.execute("SELECT calendar_date, is_trading_day FROM trade_calendar ORDER BY calendar_date").df()
    trading = pd.DatetimeIndex(cal.loc[cal.is_trading_day.eq(1), "calendar_date"]).as_unit("ns")
    return trading, pd.Timestamp(cal.calendar_date.max())


def _index_prices(con):
    """读取沪深 300 行情。"""
    frame = con.execute("""
        SELECT trade_date, open, close, preclose FROM index_daily
        WHERE baostock_code='sh.000300' ORDER BY trade_date
    """).df().set_index("trade_date")
    frame.index = pd.DatetimeIndex(frame.index).as_unit("ns")
    return frame


def make_schedule(con, cfg):
    """生成月末信号日、建仓日和估值日。"""
    trading, cal_end = _calendar(con)
    bar_end = pd.Timestamp(con.execute("SELECT max(trade_date) FROM bars").fetchone()[0])
    market = _index_prices(con)
    monthly = trading.to_series().groupby(trading.to_period("M")).agg(["first", "last"])
    # 仅保留完整月份
    last_weekday = pd.DatetimeIndex([pd.offsets.BDay().rollback(d) for d in monthly.index.to_timestamp("M")])
    complete = monthly.loc[(last_weekday <= cal_end) & (monthly["last"] <= bar_end)]
    start, end, publication = [pd.Timestamp(cfg["sample"][k]) for k in ("start", "end", "publication")]
    last_is = complete.index[complete["last"].le(end)].max()
    last_full = complete.index.max()
    records = []
    for signal_month, signal in monthly["last"].items():
        month = signal_month + 1
        if month not in complete.index:
            continue
        if signal >= start and month <= last_is:
            sample = "IS"
        elif signal > publication:
            sample = "OOS"
        else:
            sample = "warmup"
        terminal = (sample == "IS" and month == last_is) or month == last_full
        entry = monthly.at[month, "first"]
        exit_day = monthly.at[month, "last"] if terminal else monthly.at[month + 1, "first"]
        price_type = "close" if terminal else "open"
        opening = market["open"].get(entry, np.nan)
        ending = market[price_type].get(exit_day, np.nan)
        records.append({"signal_date": signal, "sample": sample, "holding_month": month.start_time,
                        "entry_date": entry, "exit_date": exit_day, "exit_price": price_type,
                        "market_return": ending / opening - 1 if opening > 0 and ending > 0 else np.nan})
    return pd.DataFrame(records, columns=["signal_date", "sample", "holding_month", "entry_date",
                        "exit_date", "exit_price", "market_return"]).set_index("signal_date")


def _positive_ratio(numerator, denominator):
    """计算两个正数的比值。"""
    return np.divide(numerator, denominator,
                     out=np.full(np.broadcast_shapes(np.shape(numerator), np.shape(denominator)), np.nan),
                     where=(numerator > 0) & (denominator > 0))


def _price_fen(reference, pct):
    """计算涨跌停价，单位为分。"""
    return np.floor(reference * (100.0 + pct) + 0.5 + 1.e-8)


def trading_masks(bars, dates, symbols, list_dates, listed_sessions):
    """标记有效交易日及开盘买卖限制。"""
    days = np.asarray(dates, dtype="datetime64[D]")[:, None]
    symbols = np.asarray(symbols, dtype=str)
    listed = np.asarray(list_dates, dtype="datetime64[D]")[None, :]
    star = np.char.startswith(symbols, "68")[None, :]
    chinext = np.char.startswith(symbols, "30")[None, :]
    growth = star | (chinext & (days >= np.datetime64("2020-08-24")))
    risk_warning = (bars["isST"] == 1) & (days < np.datetime64("2026-07-06"))
    pct = np.where(growth, 20, np.where(risk_warning, 5, 10)).astype(np.int16)
    ipo_registration = star | (chinext & (listed >= np.datetime64("2020-08-24"))) | (
        listed >= np.datetime64("2023-04-10"))
    first = listed_sessions == 0
    registration_first_five = ipo_registration & (listed_sessions >= 0) & (listed_sessions < 5)
    old_ipo = first & ~ipo_registration
    old_ipo_capped = old_ipo & (listed >= np.datetime64("2014-01-01"))
    unlimited = registration_first_five | (old_ipo & ~old_ipo_capped)
    pre = bars["preclose"]
    upper = _price_fen(pre, np.where(old_ipo_capped, 44, pct))
    lower = _price_fen(pre, -np.where(old_ipo_capped, 36, pct))
    reference_fen = _price_fen(pre, 0)
    upper = np.maximum(upper, reference_fen + 1)
    lower = np.maximum(1, np.minimum(lower, reference_fen - 1))
    high, low, op, close = (bars[c] for c in ("high", "low", "open", "close"))
    high_fen, low_fen = _price_fen(high, 0), _price_fen(low, 0)
    can_compare = ~unlimited & (pre > 0)
    sealed = can_compare & (high_fen == low_fen) & ((high_fen == upper) | (low_fen == lower))
    in_range = (op >= low) & (op <= high) & (close >= low) & (close <= high)
    valid = ((bars["tradestatus"] == 1) & (bars["volume"] > 0) & (pre > 0)
             & (low > 0) & in_range & ~sealed)
    # 开盘买卖限制
    open_fen = _price_fen(op, 0)
    opening_upper = np.where(old_ipo_capped, _price_fen(pre, 20), upper)
    opening_lower = np.where(old_ipo_capped, _price_fen(pre, -20), lower)
    no_open = (bars["tradestatus"] != 1) | ~(op > 0) | (~unlimited & ~(pre > 0))
    buy_blocked = no_open | (can_compare & (open_fen == opening_upper))
    sell_blocked = no_open | (can_compare & (open_fen == opening_lower))
    return valid, buy_blocked, sell_blocked


def create_research_views(con):
    """按换码日期衔接行情和行业记录。"""
    con.execute('''
        CREATE OR REPLACE TEMP VIEW code_changes AS
        SELECT * FROM (VALUES
          ('CN:SZSE:000022', 'CN:SZSE:001872', DATE '2018-12-26'),
          ('CN:SZSE:000043', 'CN:SZSE:001914', DATE '2019-12-16'),
          ('CN:SZSE:300114', 'CN:SZSE:302132', DATE '2025-02-17')
        ) AS t(old_code, new_code, change_date)
    ''')
    for table, view, date in [('bars', 'research_bars', 'trade_date'),
                               ('industry', 'research_industry', 'snap_date')]:
        con.execute(f'''
            CREATE OR REPLACE TEMP VIEW {view} AS
            SELECT coalesce(a.new_code, b.security_id) AS security_id,
                   b.* EXCLUDE (security_id)
            FROM {table} b
            LEFT JOIN code_changes a ON b.security_id = a.old_code
            WHERE (a.old_code IS NULL OR b.{date} < a.change_date)
              AND NOT EXISTS (
                SELECT 1 FROM code_changes n
                WHERE b.security_id = n.new_code AND b.{date} < n.change_date)
        ''')


def _entities(con):
    """建立股票代码与行情列号的映射。"""
    frame = con.execute("""
        SELECT s.security_id AS code, symbol, list_date, delist_date,
               coalesce(c.old_code, s.security_id) AS stable_code, c.change_date
        FROM security_master s LEFT JOIN code_changes c ON c.new_code=s.security_id
        WHERE ((exchange='SSE' AND (starts_with(symbol,'60') OR starts_with(symbol,'688')))
            OR (exchange='SZSE' AND (starts_with(symbol,'00') OR starts_with(symbol,'30'))))
            AND NOT EXISTS (SELECT 1 FROM code_changes c WHERE c.old_code=s.security_id)
        ORDER BY security_id
    """).df().set_index("code")
    frame["entity_pos"] = np.arange(len(frame))
    return frame


def _industry_history(con, entities, last_signal):
    """按快照日期还原行业分类。"""
    rows = con.execute("""
        SELECT snap_date, security_id AS code, nullif(trim(industry), '') AS industry
        FROM research_industry WHERE snap_date <= ? ORDER BY snap_date
    """, [last_signal]).df()
    dates = pd.DatetimeIndex(rows.snap_date.unique()).as_unit("ns")
    positions = entities.index.get_indexer(rows.code)
    used = positions >= 0
    classifications = pd.Categorical(rows.industry)
    labels = np.array([*classifications.categories, np.nan], dtype=object)
    # −1 表示行业为空，−2 表示没有快照记录
    history = np.full((len(dates) + 1, len(entities)), -2, dtype=np.int32)
    history[0] = -1
    history[dates.get_indexer(rows.snap_date[used]) + 1, positions[used]] = classifications.codes[used]
    for i in range(1, len(history)):
        carry = history[i] == -2
        history[i, carry] = history[i - 1, carry]
    return dates, history, labels


def _read_bars(con, dates, members):
    """将日行情整理为交易日 × 股票矩阵。"""
    shape = (len(dates), len(members))
    fields = ("open", "high", "low", "close", "preclose", "volume", "turn")
    bars = {field: np.full(shape, np.nan) for field in fields}
    for field in ("tradestatus", "isST"):
        bars[field] = np.full(shape, -1, dtype=np.int8)
    mapping = pd.DataFrame({"code": members.index, "j": np.arange(len(members), dtype=np.int32)})
    day_offsets = (dates - dates[0]).days.to_numpy()
    day_pos = np.full(day_offsets[-1] + 1, -1, dtype=np.int32)
    day_pos[day_offsets] = np.arange(len(dates))
    con.register("_ampstudy_symbols", mapping)
    try:
        cur = con.execute("""
            SELECT date_diff('day', ?::DATE, b.trade_date)::int AS day_offset, e.j,
                   b.open,b.high,b.low,b.close,b.preclose,b.volume,b.turn,b.tradestatus,b.isST
            FROM research_bars b JOIN _ampstudy_symbols e ON e.code=b.security_id
            WHERE b.trade_date BETWEEN ? AND ?
        """, [dates[0], dates[0], dates[-1]])
        while len(batch := cur.fetch_df_chunk(32)):
            i = day_pos[batch.day_offset.to_numpy()]
            keep = i >= 0
            j = batch.j.to_numpy()
            if not np.all(keep):
                batch, i, j = batch.iloc[keep], i[keep], j[keep]
            for field in fields:
                bars[field][i, j] = batch[field].to_numpy(dtype=float, na_value=np.nan)
            for field in ("tradestatus", "isST"):
                bars[field][i, j] = batch[field].to_numpy(dtype=np.int8, na_value=-1)
    finally:
        con.unregister("_ampstudy_symbols")
    # 换手率转为小数
    bars["turn"] /= 100
    return bars


def _price_scale(con, dates, members, close, pre):
    """计算累计复权系数并标记断点。"""
    quoted = np.isfinite(close) & (close > 0)
    reference = np.isfinite(pre) & (pre > 0)
    direct = quoted[:-1] & reference[1:]
    scale = np.ones_like(close, dtype=float)
    np.divide(close[:-1], pre[1:], out=scale[1:], where=direct)
    broken = np.zeros_like(quoted)
    i, j = np.nonzero(~direct & np.maximum.accumulate(quoted[:-1], axis=0))
    if len(i):
        change = members.change_date.to_numpy()[j]
        old = dates.to_numpy()[i] < change
        code = np.where(old, members.stable_code.to_numpy()[j], members.index.to_numpy()[j])
        gaps = pd.DataFrame({"pos": np.arange(len(i)), "code": code,
                             "d0": dates[i], "d1": dates[i + 1]})
        # 补齐相邻交易日的复权比例
        ratios = con.execute("""
            WITH events AS (
                SELECT security_id, ex_date,
                       CASE WHEN count(*) = 1 THEN max(back_factor) END AS f
                FROM adj_factors GROUP BY security_id, ex_date
            )
            SELECT CASE WHEN a.f > 0 AND b.f > 0 THEN b.f / a.f END AS ratio
            FROM gaps g
            ASOF LEFT JOIN events a ON g.code = a.security_id AND g.d0 >= a.ex_date
            ASOF LEFT JOIN events b ON g.code = b.security_id AND g.d1 >= b.ex_date
            ORDER BY g.pos
        """).fetchnumpy()["ratio"]
        ratios = np.ma.filled(ratios, np.nan)
        ok = np.isfinite(ratios) & (ratios > 0) & (old == (dates.to_numpy()[i + 1] < change))
        scale[i + 1, j] = np.where(ok, ratios, 1.)
        broken[i + 1, j] = ~ok
    np.cumprod(scale, axis=0, out=scale)
    return scale, broken


def _prepare_block(con, dates, members, all_dates):
    """整理由同一批信号共用的日行情。"""
    bars = _read_bars(con, dates, members)
    close, pre = bars["close"], bars["preclose"]
    listing = members.list_date.to_numpy(dtype="datetime64[D]")
    ipo_pos = all_dates.searchsorted(members.list_date)
    ipo_pos[listing < all_dates[0].to_datetime64()] = -100_000
    session_pos = all_dates.get_indexer(dates)
    for field in ("valid", "buy_blocked", "sell_blocked"):
        bars[field] = np.empty(close.shape, dtype=bool)
    for start in range(0, len(dates), 32):
        part = slice(start, start + 32)
        rows = {key: bars[key][part] for key in ("open", "high", "low", "close", "preclose", "volume",
                                                 "tradestatus", "isST")}
        valid, buy, sell = trading_masks(rows, dates[part], members.symbol.to_numpy(), listing,
                                         session_pos[part, None] - ipo_pos[None, :])
        bars["valid"][part], bars["buy_blocked"][part], bars["sell_blocked"][part] = valid, buy, sell
    bars["scale"], bars["break_before"] = _price_scale(con, dates, members, close, pre)
    bars["ret"] = _positive_ratio(close, pre) - 1
    return bars


def _mark(bars, price, rows):
    """停牌缺价时用前收盘参考价估值。"""
    value = bars[price][rows]
    return np.where((bars["tradestatus"][rows] == 0) & ~(value > 0), bars["preclose"][rows], value)


def _execution_frame(bars, dates, members, entry, end, exit_price):
    """计算持有期收益并记录交易状态。"""
    n = len(members)
    span = slice(entry, end + 1)
    op = _mark(bars, "open", entry)
    closes = _mark(bars, "close", span)
    links = _positive_ratio(closes, bars["preclose"][span])
    links[0] = _positive_ratio(closes[0], op)
    cumulative = np.cumprod(links, axis=0)
    exit_mark = _mark(bars, exit_price, end)
    if exit_price == "close":
        gross = cumulative[-1].copy()
    elif entry == end:
        gross = _positive_ratio(exit_mark, op)
    else:
        gross = cumulative[-2] * _positive_ratio(exit_mark, bars["preclose"][end])
    missing_exit = ~(exit_mark > 0) | ((end != entry) & ~(bars["preclose"][end] > 0))
    status = np.full(n, "observed", dtype=object)
    entry_suspended = bars["tradestatus"][entry] == 0
    exit_suspended = bars["tradestatus"][end] == 0
    status[entry_suspended | exit_suspended] = "suspended_mark"
    delisted = members.delist_date.to_numpy(dtype="datetime64[D]")
    calendar = dates.to_numpy(dtype="datetime64[D]")
    terminal = (delisted >= calendar[entry]) & (delisted <= calendar[end])
    label_date = np.full(n, calendar[end], dtype="datetime64[D]")
    final_open_day = terminal & (delisted == calendar[end]) & (exit_price == "open")
    final_open_mark = final_open_day & (exit_mark > 0)
    status[final_open_mark] = "delist_open"
    last_quote = terminal & ~final_open_mark
    if last_quote.any():
        col = np.flatnonzero(last_quote)
        day = calendar.searchsorted(delisted[col])
        # 退市日缺价时取前一交易日
        on_date = ((calendar[day] == delisted[col]) & (closes[day - entry, col] > 0)
                   & ~final_open_day[col])
        last = np.where(on_date, day, day - 1)
        inside = last >= entry
        gross[col] = np.nan
        gross[col[inside]] = cumulative[last[inside] - entry, col[inside]]
        missing_exit[col] = False
        label_date[col[inside]] = calendar[last[inside]]
        exit_suspended[col[inside]] = bars["tradestatus"][last[inside], col[inside]] == 0
        status[col] = "delist_last_quote"
    status[~np.isfinite(gross)] = "missing_path"
    status[~np.isfinite(gross) & missing_exit] = "missing_exit"
    status[~(op > 0)] = "missing_entry"
    label_date[~np.isfinite(gross)] = np.datetime64("NaT")
    return pd.DataFrame({
        "next_ret": gross - 1, "label_status": status, "label_mark_date": label_date,
        "entry_blocked_buy": bars["buy_blocked"][entry], "entry_blocked_sell": bars["sell_blocked"][entry],
        "entry_mark_suspended": entry_suspended, "exit_mark_suspended": exit_suspended,
        "terminal_event": terminal,
    }, index=members.index)


def _mean_observed(values, mask, minimum):
    """计算各股有效观测的均值。"""
    observed = mask & np.isfinite(values)
    n = observed.sum(axis=0)
    return np.divide(np.sum(values, axis=0, where=observed), n, out=np.full(len(n), np.nan), where=n >= minimum)


def _styles(bars, hist, signal, cols, market, minimum, style_window):
    """计算市值、动量、波动率、流动性和市场 β。"""
    ret = bars["ret"][hist][:, cols]
    printed = ((bars["tradestatus"][hist][:, cols] == 1) & (bars["volume"][hist][:, cols] > 0))
    turn_today = bars["turn"][signal, cols]
    # 估算流通市值
    float_cap = _positive_ratio(bars["close"][signal, cols] * bars["volume"][signal, cols], turn_today)
    observed = np.isfinite(ret)
    n = observed.sum(axis=0)
    quotes_started = np.maximum.accumulate(observed, axis=0)
    interior_gap = ((~observed) & quotes_started).any(axis=0)
    momentum = np.prod(np.where(observed, 1 + ret, 1.), axis=0) - 1
    momentum[(n < 60) | interior_gap] = np.nan
    last = slice(-style_window, None)
    short = ret[last]
    short_ok = printed[last] & np.isfinite(short)
    count = short_ok.sum(axis=0)
    mean_return = _mean_observed(short, short_ok, minimum)
    sum_sq = np.sum((short - mean_return) ** 2, axis=0, where=short_ok)
    vol = np.sqrt(np.divide(sum_sq, count - 1, out=np.full(len(count), np.nan),
                            where=(count >= minimum) & (count > 1)))
    liquidity = _mean_observed(bars["turn"][hist][:, cols][last], printed[last], minimum)
    paired = printed & observed & np.isfinite(market[:, None])
    count = paired.sum(axis=0)
    y_mean = _mean_observed(ret, paired, 60)
    x = np.broadcast_to(market[:, None], ret.shape)
    x_mean = _mean_observed(x, paired, 60)
    dx = x - x_mean
    sxx = np.sum(dx * dx, axis=0, where=paired)
    sxy = np.sum(dx * (ret - y_mean), axis=0, where=paired)
    beta = np.divide(sxy, sxx, out=np.full(len(cols), np.nan), where=(count >= 60) & (sxx > 1e-20))
    return {"size": np.log(float_cap), "momentum": momentum, "style_vol": vol, "liquidity": liquidity,
            "market_beta": beta, "market_beta_days": count}


def _signal_arrays(bars, dates, hist, signal, cols):
    """将历史价格复权到信号日。"""
    relative_scale = bars["scale"][hist][:, cols] / bars["scale"][signal, cols]
    raw_close = bars["close"][hist][:, cols]
    # 剔除最后一个复权断点之前的价格
    pre = bars["preclose"][hist][:, cols]
    good = np.isfinite(raw_close) & (raw_close > 0) & np.isfinite(pre) & (pre > 0)
    offset = np.arange(len(good))[:, None]
    last_break = np.max(np.where(bars["break_before"][hist][:, cols], offset, 0), axis=0)
    relative_scale[~good | (offset < last_break)] = np.nan
    return {"dates": dates[hist].to_numpy(), "close": raw_close * relative_scale,
            "high": bars["high"][hist][:, cols] * relative_scale,
            "low": bars["low"][hist][:, cols] * relative_scale,
            **{field: bars[field][hist][:, cols] for field in ("ret", "turn", "valid")}}


def screen_stock_pool(members, signal_date, st_flags, status_history, *, min_age, max_suspended_sessions):
    """筛选月末股票池，统计各步剔除数量。"""
    still_listed = members.delist_date.isna() | (members.delist_date > signal_date)
    listed = ((members.list_date <= signal_date) & still_listed).to_numpy()
    cutoff = signal_date - pd.Timedelta(days=min_age)
    old_enough = listed & (members.list_date <= cutoff).to_numpy()

    recent_status = status_history[-(max_suspended_sessions + 1):]
    long_suspension = (recent_status == 0).sum(axis=0) > max_suspended_sessions
    after_suspension = old_enough & ~long_suspension
    eligible = after_suspension & (st_flags == 0)

    counts = {
        "listed": int(listed.sum()),
        "excluded_new": int((listed & ~old_enough).sum()),
        "excluded_suspension": int((old_enough & long_suspension).sum()),
        "excluded_st": int((after_suspension & (st_flags == 1)).sum()),
        "excluded_unknown_st": int((after_suspension & ~np.isin(st_flags, [0, 1])).sum()),
        "eligible": int(eligible.sum()),
    }
    return listed, eligible, counts


def iter_months(con, schedule, cfg):
    """逐月返回信号日、历史行情和个股明细。"""
    create_research_views(con)
    all_dates, _ = _calendar(con)
    entities = _entities(con)
    is_dates = schedule.index[schedule["sample"].eq("IS")]
    if len(is_dates):
        industry_dates, industry_history, industry_labels = _industry_history(con, entities, is_dates.max())
        market = _index_prices(con).reindex(all_dates[all_dates <= is_dates.max()])
        market_ret = _positive_ratio(market.close.to_numpy(), market.preclose.to_numpy()) - 1
    f = cfg["factor"]
    longest = max([f["window"], *f["windows"]])
    max_suspended = f["max_suspended_sessions"]
    history_sessions = max(longest, max_suspended + 1)
    style_lookback = pd.DateOffset(months=cfg["neutralization"]["history_months"])
    schedule = schedule.sort_index()
    for _, batch in schedule.groupby(schedule.index.year):
        first_signal, last_signal = batch.index[0], batch.index[-1]
        first = max(0, min(all_dates.searchsorted(first_signal) - history_sessions + 1,
                           all_dates.searchsorted(first_signal - style_lookback, side="right")))
        stop = all_dates.searchsorted(batch.exit_date.max(), side="right")
        dates = all_dates[first:stop]
        members = entities.loc[(entities.list_date <= last_signal) &
                               (entities.delist_date.isna() | (entities.delist_date >= first_signal))]
        bars = _prepare_block(con, dates, members, all_dates)
        for signal_date, row in batch.iterrows():
            signal, entry, end = (dates.get_loc(d) for d in (signal_date, row.entry_date, row.exit_date))
            active, in_pool, pool_counts = screen_stock_pool(
                members, signal_date, bars["isST"][signal], bars["tradestatus"][:signal + 1],
                min_age=f["min_age"], max_suspended_sessions=max_suspended)
            cols = np.flatnonzero(in_pool)
            hist = slice(max(0, signal - longest + 1), signal + 1)
            wide = _signal_arrays(bars, dates, hist, signal, cols)
            styles = {}
            if row["sample"] == "IS":
                start = dates.searchsorted(signal_date - style_lookback, side="right")
                styles = _styles(bars, slice(start, signal + 1), signal, cols,
                                 market_ret[first + start:first + signal + 1], f["min_days"], f["window"])
                vintage = industry_dates.searchsorted(signal_date, side="right")
                styles["industry"] = industry_labels[industry_history[vintage, members.entity_pos.to_numpy()[cols]]]
            info = pd.DataFrame(styles, index=members.index[cols])
            execution = _execution_frame(bars, dates, members, entry, end, row.exit_price).iloc[active]
            info = info.join(execution)
            eligible = members.iloc[cols]
            info["signal_ticker"] = np.where(eligible.change_date.gt(signal_date),
                                             eligible.stable_code, eligible.index)
            info.index = pd.Index(eligible.stable_code.to_numpy(), name="code")
            execution.index = pd.Index(members.loc[active, "stable_code"].to_numpy(), name="code")
            info.attrs["pool_counts"] = pool_counts
            info.attrs["execution"] = execution
            yield signal_date, wide, info
