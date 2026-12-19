from datetime import date

import pandas as pd

from data import nse

SAMPLE = '''Participant wise Open Interest (no. of contracts) in Futures & Options segment as on Dec 18, 2026
Client Type,Future Index Long,Future Index Short,Future Stock Long,Future Stock Short,Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short,Total Long Contracts,Total Short Contracts
Client,150000,100000,2000000,1500000,400000,300000,350000,280000,5000000,4000000
DII,20000,70000,500000,400000,10000,20000,30000,15000,900000,1000000
FII,90000,160000,1000000,1200000,250000,200000,310000,260000,2600000,2900000
Pro,50000,50000,800000,900000,500000,500000,470000,480000,2500000,2700000
TOTAL,310000,380000,4300000,4000000,1160000,1020000,1160000,1035000,11000000,10600000
'''


def test_parse_participant_oi():
    df = nse.parse_participant_oi(SAMPLE, date(2026, 12, 18))
    assert set(df.client) == {"CLIENT", "DII", "FII", "PRO"}        # TOTAL row dropped
    fii = df[df.client == "FII"].iloc[0]
    assert fii.idx_fut_net == 90000 - 160000
    assert fii.idx_call_net == 250000 - 310000 and fii.idx_put_net == 200000 - 260000
    assert (df.date == pd.Timestamp("2026-12-18")).all()


def test_append_history_has_no_duplicates(tmp_path):
    p = tmp_path / "h.csv"
    d1 = nse.parse_participant_oi(SAMPLE, date(2026, 12, 18))
    nse.append_history(d1, p, ["date", "client"])
    out = nse.append_history(d1, p, ["date", "client"])               # re-run the same day
    assert len(out) == 4
    d2 = nse.parse_participant_oi(SAMPLE, date(2026, 12, 21))
    out = nse.append_history(d2, p, ["date", "client"])
    assert len(out) == 8 and out.date.is_monotonic_increasing
