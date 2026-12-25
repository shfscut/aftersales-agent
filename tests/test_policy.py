"""售后政策计算：边界天数和政策文档一致（7 天退、15 天换、1 年保修）。"""

from datetime import date, timedelta

import pytest

from aftersales.biz.policy import warranty_status

TODAY = date(2026, 12, 25)


@pytest.mark.parametrize(
    ("days", "ret", "exch", "warranty"),
    [(0, True, True, True), (7, True, True, True), (8, False, True, True), (15, False, True, True),
     (16, False, False, True), (20, False, False, True), (365, False, False, True), (366, False, False, False)],
)
def test_eligibility_boundaries(days, ret, exch, warranty):
    s = warranty_status(TODAY - timedelta(days=days), TODAY)
    assert (s["return_eligible"], s["exchange_eligible"], s["in_warranty"]) == (ret, exch, warranty)
    assert s["days_since_delivery"] == days


def test_not_delivered_has_no_eligibility():
    s = warranty_status(None, TODAY)
    assert s["delivered"] is False and not any(s[k] for k in ("return_eligible", "exchange_eligible", "in_warranty"))


def test_order_1001_matches_scenario_2():
    s = warranty_status(TODAY - timedelta(days=20), TODAY)
    assert "在保修期内" in s["summary"] and s["warranty_until"] == "2027-12-05"
