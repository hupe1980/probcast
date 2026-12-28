"""What is not a real number is refused by name, never converted into a score."""

import datetime as dt
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import probcast as pc

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 1, 1, tzinfo=UTC)
LEVELS = [0.1, 0.5, 0.9]
Q = np.tile([1.0, 2.0, 3.0], (4, 1))
Y = np.array([1.5, 2.0, 2.5, 3.5])
ABOVE = pc.Weight.above(2.0)


def _object(a):
    out = np.asarray(a).astype(object)
    out.flat[0] = "1.0"
    return out


WRONG = {
    "text": lambda a: np.asarray(a).astype(str),
    "text in a list": lambda a: np.asarray(a).astype(str).tolist(),
    "text in an object array": _object,
    "dates": lambda a: np.full(np.shape(a), np.datetime64("2026-01-01")),
    "not a time": lambda a: np.full(np.shape(a), np.datetime64("NaT", "s")),
    "durations": lambda a: np.full(np.shape(a), np.timedelta64(1, "s")),
    "complex": lambda a: np.asarray(a) + 0j,
    "complex in a list": lambda a: (np.asarray(a) + 0j).tolist(),
    "masked": lambda a: np.ma.MaskedArray(a, mask=np.arange(np.size(a)).reshape(np.shape(a)) == 0),
    "masked in a list": lambda a: list(np.ma.MaskedArray(a, mask=np.arange(np.size(a)).reshape(np.shape(a)) == 0)),
    "bytes": lambda a: np.asarray(a).astype("S"),
}

DAY = dt.date(2026, 1, 30)
GRID = dict(start=T0, step_minutes=60, day=DAY, tz="UTC")
HISTORY = np.arange(24 * 29, dtype=float) % 24
PATHS = np.arange(12.0).reshape(3, 4)
P = [0.1, 0.4, 0.6, 0.8]

ENTRIES = {
    "score forecast": (Q, "forecast", lambda v: pc.score(v, Y, LEVELS)),
    "score observed": (Y, "observed", lambda v: pc.score(Q, v, LEVELS)),
    "score levels": (np.array(LEVELS), "levels", lambda v: pc.score(Q, Y, v)),
    "reliability": (Q, "forecast", lambda v: pc.reliability(v, Y, LEVELS)),
    "murphy": (Y, "observed", lambda v: pc.murphy(Q, v, 0.5, LEVELS)),
    "recalibrate": (Q, "past", lambda v: pc.recalibrate(Q, v, Y, LEVELS)),
    "track": (Q, "past day 0", lambda v: pc.track(Q, [v], [Y], LEVELS)),
    "forecast": (HISTORY, "history", lambda v: pc.forecast("naive-week", v, **GRID)),
    "conformal": (HISTORY, "errors", lambda v: pc.conformal(np.ones(24), v, **GRID)),
    "point": (HISTORY, "history", lambda v: pc.point("naive-week", v, **GRID)),
    "lagged": (HISTORY, "history", lambda v: pc.lagged(v, 1, **GRID)),
    "by_local_time": (HISTORY, "history", lambda v: pc.by_local_time(v, **GRID)),
    "lag1": (HISTORY, "values", lambda v: pc.lag1(v)),
    "sample": (Q, "forecast", lambda v: pc.sample(v, pc.Copula.ar1(4, 0.5), LEVELS)),
    "crps": (Y, "samples", lambda v: pc.crps(v, 2.0)),
    "tw_crps": (Y, "samples", lambda v: pc.tw_crps(v, 2.0, ABOVE)),
    "path_scores": (PATHS, "paths", lambda v: pc.path_scores(v, Y)),
    "path_scores observed": (Y, "observed", lambda v: pc.path_scores(PATHS, v)),
    "energy_score": (PATHS, "paths", lambda v: pc.energy_score(v, Y)),
    "variogram_score": (PATHS, "paths", lambda v: pc.variogram_score(v, Y)),
    "tw_pinball": (Q, "forecast", lambda v: pc.tw_pinball(v, Y, weight=ABOVE, levels=LEVELS)),
    "exceedance": (Q, "forecast", lambda v: pc.exceedance(v, 2.0, levels=LEVELS)),
    "exceedance limit": (Y, "limit", lambda v: pc.exceedance(Q, v, levels=LEVELS)),
    "event limit": (Y, "limit", lambda v: pc.EventScoring(limit=v)._spec("s")),
    "brier": (np.array(P), "probabilities", lambda v: pc.brier(v, Y, 2.0)),
    "brier limit": (Y, "limit", lambda v: pc.brier(P, Y, v)),
    "brier_reliability": (np.array(P), "probabilities", lambda v: pc.brier_reliability(v, [0, 1, 0, 1])),
    "events": (np.array([0.0, 1, 0, 1]), "events", lambda v: pc.brier_reliability(P, v)),
    "hits": (np.array([0.0, 1, 0, 1]), "hits", lambda v: pc.christoffersen(v, 0.8)),
    "diebold_mariano": (Y, "differences", lambda v: pc.diebold_mariano(v)),
    "giacomini_white": (Y, "differences", lambda v: pc.giacomini_white(v)),
    "tariff": (Q, "forecast", lambda v: pc.Tariff(2, 1).cost(v, Y, levels=LEVELS)),
    "peaks": (Y, "forecast", lambda v: pc.PeakClassification().point(v, Y, step_minutes=15)),
    "publications": (Y, "value", lambda v: pc.Publications(start=[T0] * 4, published_at=[T0] * 4, value=v)),
    "read_history": (Y, "value", lambda v: pc.read_history(
        {"time": [T0 + dt.timedelta(hours=i) for i in range(4)], "value": v}, step_minutes=60, series=None)),
}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("kind", WRONG)
def test_a_wrong_kind_of_value_is_refused_by_name(entry, kind):
    good, name, call = ENTRIES[entry]
    with pytest.raises(ValueError, match=name):
        call(WRONG[kind](good))


@pytest.mark.parametrize("kind", WRONG)
def test_a_model_that_returns_a_wrong_kind_fails_its_day(kind):
    def model(task):
        return WRONG[kind](np.tile([1.0, 2.0, 3.0], (24, 1)))

    board = pc.Board("metered@11:30", reference="naive-week")
    board.run("s", HISTORY, start=T0, step_minutes=60, first=DAY - dt.timedelta(days=1),
              last=DAY - dt.timedelta(days=1), tz="UTC", levels=LEVELS, models=[model])
    assert len(board.failures) == 1 and "the model's forecast" in board.failures[0]["reason"]
    assert board.get("s", "model", DAY - dt.timedelta(days=1)) is None


def test_real_numbers_of_every_container_pass_unchanged():
    want = pc.score(Q, Y, LEVELS).wis
    for forecast, observed in [
        (Q.tolist(), Y.tolist()), (Q[:, ::-1][:, ::-1], np.repeat(Y, 2)[::2]), (np.asfortranarray(Q), Y.astype(">f8")),
        (pd.DataFrame(Q).astype("Float64"), pd.Series(Y, dtype="Float64")), (Q.astype(int), [Decimal(str(v)) for v in Y]),
        (np.ma.MaskedArray(Q), [np.float32(v) for v in Y]),
    ]:
        assert pc.score(forecast, observed, LEVELS).wis == want
    gap = [1.5, None, 2.5, 3.5]
    for observed in (gap, pd.array(gap, dtype="Float64"), np.array(gap, dtype=object), pd.Series([1.5, pd.NA, 2.5, 3.5])):
        s = pc.score(Q, observed, LEVELS, skip_missing=True)
        assert (s.cases, s.missing) == (3, 1)
    assert pc.brier_reliability([0.2, 0.9], [False, True])["events"] == 1


def test_missing_limits_and_events_are_not_no_event():
    with pytest.raises(ValueError, match="limit 1 is nan"):
        pc.brier([0.1, 0.8], [1.0, 2.0], [0.5, np.nan])
    for limit in (np.nan, np.inf, None):
        with pytest.raises(ValueError, match="limit 0"):
            pc.brier([0.1, 0.8], [1.0, 2.0], limit)
    with pytest.raises(ValueError, match="events 1 is missing"):
        pc.brier_reliability([0.1, 0.8], [True, None])
    with pytest.raises(ValueError, match="events 0 is 2.0"):
        pc.brier_reliability([0.1, 0.8], [2, 1])
    want = pc.christoffersen([True, False, None, True, True], 0.8)
    for missing in (np.nan, pd.NA):
        assert pc.christoffersen([1, 0, missing, 1.0, True], 0.8) == want


def test_rows_with_other_labels_are_not_paired_by_position():
    hours = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    forecast = pd.DataFrame(Q, index=hours)
    same = pd.Series(Y, index=hours.tz_convert("Europe/Berlin"))
    want = pc.score(Q, Y, LEVELS).wis
    for observed in (same, Y, pd.Series(Y)):
        assert pc.score(forecast, observed, LEVELS).wis == want
    for index in (hours + pd.Timedelta(hours=1), hours[::-1], hours.tz_localize(None), list("abcd")):
        with pytest.raises(ValueError, match="different pandas indexes"):
            pc.score(forecast, pd.Series(Y, index=index), LEVELS)


def test_settings_out_of_range_are_value_errors():
    for call in (
        lambda: pc.PathScoring(seed=-1), lambda: pc.sample(Q, pc.Copula.ar1(4, 0.5), LEVELS, seed=2**64),
        lambda: pc.score(Q, Y, 0.5), lambda: pc.score(Q, Y, "0.5"), lambda: pc.crps(Y, "2.0"),
        lambda: pc.Weight.above("400"), lambda: pc.Weight.above(np.nan),
        lambda: pc.lagged(HISTORY, -1, **GRID),
        lambda: pc.path_scores(PATHS, Y, limit=5.0),
        lambda: pc.Board("metered@11:30", bounds=("0", 1)),
    ):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(ValueError, match="float32.*np.round"):
        pc.score(Q, Y, np.array(LEVELS, dtype=np.float32))
    assert pc.score(Q, Y, (x / 10 for x in (1, 5, 9))).wis == pc.score(Q, Y, LEVELS).wis


def test_messages_name_nothing_that_python_lacks():
    crossed = [[3.0, 2.0, 1.0]]
    board = pc.Board("metered@11:30", validation_days=3)
    board.run("s", HISTORY, start=T0, step_minutes=60, first=DAY - dt.timedelta(days=2),
              last=DAY - dt.timedelta(days=2), tz="UTC", levels=LEVELS)
    for call in (lambda: pc.score(crossed, [1.0], LEVELS), lambda: pc.exceedance(Q, 9.0, levels=LEVELS),
                 lambda: board.rank("brier"), lambda: board.rank("wis"),
                 lambda: board.peak_classification("s", "m")):
        with pytest.raises(ValueError) as e:
            call()
        assert "::" not in str(e.value) and "with_" not in str(e.value), e.value


def test_weighted_path_scores_chain_paths_and_outcome():
    chained, y = np.maximum(PATHS, 4.0), np.maximum(Y, 4.0)
    w = pc.Weight.above(4.0)
    assert pc.energy_score(PATHS, Y, weight=w) == pytest.approx(pc.energy_score(chained, y), abs=1e-12)
    assert pc.variogram_score(PATHS, Y, weight=w) == pytest.approx(pc.variogram_score(chained, y), abs=1e-12)
    assert pc.energy_score(PATHS, Y, weight=w) != pc.energy_score(PATHS, Y)


def test_nixtla_reads_only_models_as_medians():
    n = 24
    frame = {"unique_id": ["a"] * n, "ds": [T0 + dt.timedelta(hours=i) for i in range(n)],
             "cutoff": [T0 - dt.timedelta(hours=1)] * n, "y": [1.0] * n, "temperature": [5.0] * n,
             "ARIMA": [2.0] * n, "ARIMA-lo-80": [1.0] * n, "ARIMA-hi-80": [3.0] * n, "TimeGPT": [2.0] * n}

    def read(median, frame=frame):
        batch = pc.read_archives(frame, tz="UTC", step_minutes=60, levels=None, columns=pc.Columns.nixtla(median=median))
        return sorted(model for _, model in batch.archives)

    assert read(True) == ["ARIMA"]
    points = {k: v for k, v in frame.items() if "-" not in k}
    assert read(["TimeGPT", "ARIMA"], points) == ["ARIMA", "TimeGPT"]
    with pytest.raises(ValueError, match="name them"):
        read(True, points)
    with pytest.raises(ValueError, match="Prophet: no such column"):
        read(["Prophet"])
    with pytest.raises(ValueError, match="list of column names"):
        pc.Columns.nixtla(median="TimeGPT")


def test_imported_levels_pass_the_common_check():
    cells = {"series": ["a"] * 24, "model": ["m"] * 24, "issued_at": [T0] * 24,
             "slot": [T0 + dt.timedelta(hours=h) for h in range(24)], "level": [0.5] * 24, "value": [1.0] * 24}
    for levels, message in (([0.5, 0.5], "increasing"), ([0.5, 1.0], "outside"), ([0.50001], "multiple"), ([], "level")):
        with pytest.raises(ValueError, match=message):
            pc.read_archives(cells, tz="UTC", step_minutes=60, levels=levels)
