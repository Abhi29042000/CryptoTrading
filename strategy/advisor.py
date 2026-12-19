"""Option-strategy suggestions that fit the market view (directional bias + volatility context)."""


def suggest_option_strategy(bias: float, pcr: float, support: float, resistance: float, spot: float, step=50) -> list[dict]:
    atm = round(spot / step) * step
    out = []
    if bias >= 1.5:
        out.append(dict(name="Bull Call Spread", legs=f"Buy {atm} CE, Sell {atm + 4 * step} CE",
                        why="Strong bullish confluence; defined risk, cheaper than outright call"))
        out.append(dict(name="Bull Put Spread (credit)", legs=f"Sell {int(support)} PE, Buy {int(support) - 2 * step} PE",
                        why="Put-wall support below; collect premium while price holds above it"))
    elif bias <= -1.5:
        out.append(dict(name="Bear Put Spread", legs=f"Buy {atm} PE, Sell {atm - 4 * step} PE",
                        why="Strong bearish confluence; defined risk"))
        out.append(dict(name="Bear Call Spread (credit)", legs=f"Sell {int(resistance)} CE, Buy {int(resistance) + 2 * step} CE",
                        why="Call-wall resistance above; collect premium while price stays under it"))
    else:
        out.append(dict(name="Iron Condor", legs=f"Sell {int(support)} PE / {int(resistance)} CE, buy wings {2 * step} pts further out",
                        why="No directional edge and OI walls bracket spot; range-bound view"))
    return out
