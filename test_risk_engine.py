from decimal import Decimal
from risk_engine import (
    RiskEngine, RiskConfig, AccountState, ProposedOrder, OpenPosition,
    SetupGrade, D,
)


def fresh_account(**overrides):
    base = dict(
        sleeve_equity=D("10000"),
        start_of_day_equity=D("10000"),
        settled_cash=D("10000"),
        realized_pnl_today=D("0"),
        open_positions=(),
    )
    base.update(overrides)
    return AccountState(**base)


def good_order(**overrides):
    base = dict(
        symbol="AAPL", grade=SetupGrade.B,
        entry=D("100"), stop=D("98"),
        quote_age_seconds=2.0, avg_daily_volume=50_000_000,
    )
    base.update(overrides)
    return ProposedOrder(**base)


ENG = RiskEngine()


def test_clean_order_approved():
    d = ENG.validate(good_order(), fresh_account())
    assert d.approved, d.reasons
    assert d.computed_shares == 25
    assert d.risk_dollars == D("50.00")


def test_oversized_notional_blocked():
    d = ENG.validate(good_order(stop=D("99.99")), fresh_account())
    assert not d.approved
    assert any("notional" in r.lower() and "cap" in r.lower() for r in d.reasons)


def test_heat_cap_blocked():
    big = OpenPosition(symbol="NVDA", entry=D("100"), stop=D("80"), shares=29)
    d = ENG.validate(good_order(), fresh_account(open_positions=(big,)))
    assert not d.approved
    assert any("heat" in r.lower() for r in d.reasons)


def test_settled_cash_guard_blocked():
    d = ENG.validate(good_order(), fresh_account(settled_cash=D("100")))
    assert not d.approved
    assert any("settled cash" in r.lower() for r in d.reasons)


def test_tier2_breaker_blocks():
    d = ENG.validate(good_order(), fresh_account(realized_pnl_today=D("-350")))
    assert not d.approved
    assert any("tier-2" in r.lower() for r in d.reasons)


def test_tier1_breaker_halves_size():
    d = ENG.validate(good_order(), fresh_account(realized_pnl_today=D("-200")))
    assert d.approved, d.reasons
    assert d.computed_shares == 12
    assert any("tier-1" in n.lower() for n in d.notes)


def test_stop_above_entry_blocked():
    d = ENG.validate(good_order(stop=D("101")), fresh_account())
    assert not d.approved
    assert any("stop below entry" in r.lower() for r in d.reasons)


def test_stale_quote_blocked():
    d = ENG.validate(good_order(quote_age_seconds=30.0), fresh_account())
    assert not d.approved
    assert any("stale" in r.lower() for r in d.reasons)


def test_low_price_blocked():
    d = ENG.validate(good_order(entry=D("3"), stop=D("2.5")), fresh_account())
    assert not d.approved
    assert any("below min" in r.lower() for r in d.reasons)


def test_low_volume_blocked():
    d = ENG.validate(good_order(avg_daily_volume=100_000), fresh_account())
    assert not d.approved
    assert any("adv" in r.lower() for r in d.reasons)


def test_max_positions_blocked():
    p = OpenPosition(symbol="X", entry=D("10"), stop=D("9"), shares=1)
    d = ENG.validate(good_order(), fresh_account(open_positions=(p, p, p, p)))
    assert not d.approved
    assert any("max concurrent" in r.lower() for r in d.reasons)


def test_claimed_shares_mismatch_blocked():
    d = ENG.validate(good_order(claimed_shares=100), fresh_account())
    assert not d.approved
    assert any("claimed shares" in r.lower() for r in d.reasons)


def test_claimed_shares_match_ok():
    d = ENG.validate(good_order(claimed_shares=25), fresh_account())
    assert d.approved, d.reasons


def test_nonpositive_equity_fails_closed():
    d = ENG.validate(good_order(), fresh_account(start_of_day_equity=D("0")))
    assert not d.approved


if __name__ == "__main__":
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {e!r}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
