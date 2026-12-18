"""The acceptance CLI refuses unknown profiles and never reports a missing test as PASS."""
from quant_engine import acceptance


def test_unsupported_profile_is_refused():
    assert acceptance.main(["--case", "core", "--profile", "dev"]) == 2
    assert acceptance.main(["--profile", "no_such_profile"]) == 2


def test_missing_outcomes_stay_not_run():
    rows = acceptance._correctness([{"test_id": "T-01", "variant": "core", "status": "PASS",
                                     "nodeid": "x", "notes": ""}], {}, "snap")
    status = {r["test_id"]: r["actual_status"] for r in rows}
    assert status["T-01"] == "PASS"
    assert {v for k, v in status.items() if k != "T-01"} == {"NOT_RUN"}
    assert len(status) == 14
