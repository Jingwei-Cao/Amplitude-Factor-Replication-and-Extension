"""模拟受开盘交易限制的多头组合。"""

import numpy as np
import pandas as pd


def _fill_orders(current, target, cash, nav, can_buy, can_sell, fee):
    """计算成交后的持仓、现金、换手率和受阻订单数。"""
    scale = 1.
    for _ in range(40):
        delta = scale*target-current
        sales = np.where(can_sell, np.maximum(-delta, 0.), 0.)
        buys = np.where(can_buy, np.maximum(delta, 0.), 0.)
        # 先卖后买，现金不足时按比例缩减买单
        available_cash = cash + sales.sum()*(1-fee)
        requested_cash = buys.sum()*(1+fee)
        if requested_cash > available_cash:
            buys *= available_cash/requested_cash
        turnover = (sales.sum()+buys.sum())/nav
        new_scale = 1-fee*turnover
        if abs(new_scale-scale) <= 8*np.finfo(float).eps:
            ending_cash = max(0., available_cash-buys.sum()*(1+fee))
            return (current-sales+buys, ending_cash, turnover, int(((delta>0) & ~can_buy).sum()),
                    int(((delta<0) & ~can_sell).sum()))
        scale = new_scale
    raise ArithmeticError("开盘成交金额与扣费后资金未收敛")


def long_only_path(signal, execution_by_date, fee):
    """按月调仓，跟踪受限 G1 组合的费后净值。"""
    cash = 1.
    holdings = pd.Series(dtype=float)
    records = []
    for date, cross in signal.groupby(level="date", sort=True):
        before = cash + holdings.sum()
        if not np.isfinite(before) or before <= 0:
            records.append({**dict.fromkeys(records[-1], np.nan), "date": date})
            continue
        cross = cross.droplevel("date").dropna().sort_index().sort_values(kind="stable")
        target_codes = cross.index[:(len(cross) + 4) // 5] if cross.nunique() > 1 and len(cross) >= 5 else []
        codes = holdings.index.union(pd.Index(target_codes))
        quotes = execution_by_date[date].reindex(codes)
        current = holdings.reindex(codes, fill_value=0.)
        target = pd.Series(0., index=codes)
        if len(target_codes):
            target.loc[target_codes] = before / len(target_codes)
        can_buy = quotes.entry_blocked_buy.eq(False).to_numpy(dtype=bool, na_value=False)
        can_sell = quotes.entry_blocked_sell.eq(False).to_numpy(dtype=bool, na_value=False)
        values, cash, turnover, buy_blocked, sell_blocked = _fill_orders(
            current.to_numpy(), target.to_numpy(), cash, before, can_buy, can_sell, fee)
        holdings = pd.Series(values, index=codes)
        holdings = holdings[holdings > 0]
        labels = quotes.loc[holdings.index, "next_ret"]
        marked = holdings * (1 + labels)
        if labels.isna().any():
            cash = np.nan
        # 退市持仓转为现金
        retired = quotes.loc[holdings.index, "terminal_event"].eq(True)
        cash += marked.loc[retired].sum()
        holdings = marked.loc[~retired]
        after = cash + holdings.sum()
        records.append({
            "date": date, "net": after / before - 1,
            "net_nav": after, "turnover": turnover, "fee_cost": fee * turnover,
            "cash_weight": cash / after if after > 0 else np.nan,
            "buy_blocked": buy_blocked, "sell_blocked": sell_blocked,
            "terminal_marks": int(retired.sum()), "missing_held": int(labels.isna().sum()),
            "targets": len(target_codes), "held": len(holdings),
        })
    return pd.DataFrame(records).set_index("date")


def long_only_accounts(signals, execution_by_date, fee):
    """汇总各因子的受限多头账户。"""
    paths = {factor: long_only_path(signal, execution_by_date, fee)
             for factor, signal in signals.items()}
    return pd.concat(paths, names=["factor", "date"]).reset_index()
