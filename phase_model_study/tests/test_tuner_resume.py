"""The tuner goes on after a stop (power cut, time limit) with the same result as one run."""

import csv
import json

import pytest

from benchmark import runner, tuner
from tests.test_benchmark import make_windows

SPACE = {"f_lo": {"type": "float", "low": 0.5, "high": 15, "log": True},
         "f_hi": {"type": "float", "low": 25, "high": 200},
         "order": {"type": "choice", "values": [2, 4]},
         "constraints": ["f_lo < f_hi"]}


@pytest.fixture
def setup(tmp_path):
    wdir = tmp_path / "windows"
    wdir.mkdir()
    make_windows(wdir, n=4, noise=0.3)
    space = tmp_path / "space.json"
    space.write_text(json.dumps(SPACE))
    return tmp_path, wdir, space


def args(wdir, space, out, *extra, trials=8):
    return ["--windows", str(wdir), "--split", "val", "--method", "bandpass", "--space", str(space),
            "--trials", str(trials), "--out-dir", str(out), *extra]


def trials_without_time(out, stem="bandpass__conj"):
    with open(out / "tuning" / f"{stem}__trials.csv") as fh:
        return [{k: v for k, v in r.items() if k != "seconds"} for r in csv.DictReader(fh)]


def best(out, stem="bandpass__conj"):
    b = json.loads((out / "tuning" / f"{stem}__best.json").read_text())
    b["tuning_windows"] = [p.split("/")[-1] for p in b["tuning_windows"]]
    return b


def rows_without_time(path):
    """results.csv rows as written, minus runtime_ms (timing differs from run to run)."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    drop = rows[0].index("runtime_ms")
    return [r[:drop] + r[drop + 1:] for r in rows]


class Stop(Exception):
    pass


def crash_after(monkeypatch, name, k):
    """Make tuner.<name> raise after k calls (a power cut in the middle of a run)."""
    real, calls = getattr(tuner, name), [0]

    def wrapped(*a, **kw):
        if calls[0] >= k:
            raise Stop
        calls[0] += 1
        return real(*a, **kw)
    monkeypatch.setattr(tuner, name, wrapped)


def test_stop_and_go_on_gives_the_same_trials_and_result(setup, monkeypatch):
    tmp, wdir, space = setup
    tuner.main(args(wdir, space, tmp / "one", "--final"))

    crash_after(monkeypatch, "score_trial", 3)
    with pytest.raises(Stop):
        tuner.main(args(wdir, space, tmp / "two", "--final"))
    monkeypatch.undo()
    lines = (tmp / "two" / "tuning" / "bandpass__conj__trials.jsonl").read_text().splitlines()
    assert len(lines) == 1 + 3                       # meta and the 3 finished trials
    tuner.main(args(wdir, space, tmp / "two", "--final"))

    assert trials_without_time(tmp / "one") == trials_without_time(tmp / "two")
    assert best(tmp / "one") == best(tmp / "two")
    assert rows_without_time(tmp / "one" / "results.csv") == rows_without_time(tmp / "two" / "results.csv")


def test_final_rows_are_the_bytes_the_runner_writes(setup):
    tmp, wdir, space = setup
    tuner.main(args(wdir, space, tmp / "a", "--final"))
    p = best(tmp / "a")["params"]
    windows = tuner.scorable(runner.list_windows(wdir, "val"), "conj", (1.0, 200.0))
    runner.write_rows(runner.run(windows, "bandpass", p, "conj"), tmp / "ref.csv")
    assert rows_without_time(tmp / "a" / "results.csv") == rows_without_time(tmp / "ref.csv")
    # same line endings and quoting as the runner: only the runtime digits may differ
    got, ref = (tmp / "a" / "results.csv").read_bytes(), (tmp / "ref.csv").read_bytes()
    assert got.count(b"\r\n") == ref.count(b"\r\n") and got.count(b'"') == ref.count(b'"')


def test_stop_in_the_final_run_and_a_rerun_after_it_finished(setup, monkeypatch):
    tmp, wdir, space = setup
    tuner.main(args(wdir, space, tmp / "one", "--final"))
    crash_after(monkeypatch, "score_window", 2)
    with pytest.raises(Stop):
        tuner.main(args(wdir, space, tmp / "two", "--final"))
    monkeypatch.undo()
    assert not (tmp / "two" / "results.csv").exists()          # nothing half-written
    tuner.main(args(wdir, space, tmp / "two", "--final"))
    one, two = rows_without_time(tmp / "one" / "results.csv"), rows_without_time(tmp / "two" / "results.csv")
    assert one == two and len(two) == 1 + 4
    tuner.main(args(wdir, space, tmp / "two", "--final"))      # done already: no second copy
    assert rows_without_time(tmp / "two" / "results.csv") == two


def test_a_stop_while_writing_results_csv_is_repaired(setup):
    tmp, wdir, space = setup
    out = tmp / "a"
    out.mkdir()
    (out / "results.csv").write_text("earlier rows of another method\n")
    tuner.main(args(wdir, space, out, "--final"))
    full = (out / "results.csv").read_bytes()
    # as if the power went off half way through writing our rows
    mark = out / "tuning" / "bandpass__conj__final.json"
    m = json.loads(mark.read_text())
    m["status"] = "appending"
    mark.write_text(json.dumps(m))
    (out / "results.csv").write_bytes(full[: m["start_byte"] + 40])
    tuner.main(args(wdir, space, out, "--final"))
    assert (out / "results.csv").read_bytes() == full
    assert full.startswith(b"earlier rows of another method\n")


def test_rows_written_by_someone_else_are_not_overwritten(setup):
    tmp, wdir, space = setup
    out = tmp / "a"
    tuner.main(args(wdir, space, out, "--final"))
    mark = out / "tuning" / "bandpass__conj__final.json"
    m = json.loads(mark.read_text())
    m["status"] = "appending"
    mark.write_text(json.dumps(m))
    (out / "results.csv").write_text("something else entirely\n")
    with pytest.raises(SystemExit, match="changed after byte"):
        tuner.main(args(wdir, space, out, "--final"))


def test_a_line_cut_off_by_a_power_cut_is_dropped(setup):
    tmp, wdir, space = setup
    tuner.main(args(wdir, space, tmp / "one", trials=5))
    tuner.main(args(wdir, space, tmp / "two", trials=3))
    ck = tmp / "two" / "tuning" / "bandpass__conj__trials.jsonl"
    with open(ck, "a") as fh:
        fh.write('{"trial": 3, "params_js')               # half a line
    tuner.main(args(wdir, space, tmp / "two", trials=5))
    assert trials_without_time(tmp / "one") == trials_without_time(tmp / "two")
    assert all(json.loads(l) for l in ck.read_text().splitlines())


def test_more_trials_go_on_with_the_same_series(setup):
    tmp, wdir, space = setup
    tuner.main(args(wdir, space, tmp / "one", trials=8))
    tuner.main(args(wdir, space, tmp / "two", trials=5))
    tuner.main(args(wdir, space, tmp / "two", trials=8))
    assert trials_without_time(tmp / "one") == trials_without_time(tmp / "two")
    assert best(tmp / "one") == best(tmp / "two")


def test_a_different_run_is_refused_and_fresh_starts_over(setup, tmp_path):
    tmp, wdir, space = setup
    tuner.main(args(wdir, space, tmp / "a", trials=3))
    with pytest.raises(SystemExit, match="seed"):
        tuner.main(args(wdir, space, tmp / "a", "--seed", "1", trials=3))
    other = tmp / "space2.json"
    other.write_text(json.dumps(dict(SPACE, order={"type": "choice", "values": [2]})))
    with pytest.raises(SystemExit, match="space"):
        tuner.main(args(wdir, other, tmp / "a", trials=3))
    tuner.main(args(wdir, space, tmp / "a", "--seed", "1", "--fresh", trials=3))
    assert json.loads((tmp / "a" / "tuning" / "bandpass__conj__best.json").read_text())["seed"] == 1


def test_fresh_refuses_when_final_rows_are_already_in_results(setup):
    tmp, wdir, space = setup
    tuner.main(args(wdir, space, tmp / "a", "--final", trials=3))
    with pytest.raises(SystemExit, match="already in"):
        tuner.main(args(wdir, space, tmp / "a", "--final", "--fresh", trials=3))


def test_time_limit_pauses_with_exit_75_and_the_rerun_finishes(setup):
    tmp, wdir, space = setup
    with pytest.raises(SystemExit) as e:
        tuner.main(args(wdir, space, tmp / "two", "--max-minutes", "0", trials=4))
    assert e.value.code == tuner.EXIT_PAUSED
    assert not (tmp / "two" / "tuning" / "bandpass__conj__best.json").exists()
    tuner.main(args(wdir, space, tmp / "two", trials=4))
    tuner.main(args(wdir, space, tmp / "one", trials=4))
    assert trials_without_time(tmp / "one") == trials_without_time(tmp / "two")


def test_plan_is_the_old_one_by_one_series():
    import numpy as np
    space, cons = SPACE.copy(), [("f_lo", "<", "f_hi")]
    space.pop("constraints")
    rng = np.random.default_rng(4)
    old = [{"a": 1, **{"f_lo": 2.0}}] + [{"a": 1, **tuner.sample(space, cons, rng)} for _ in range(5)]
    assert tuner.plan_trials(space, cons, 6, 4, {"f_lo": 2.0}, {"a": 1}) == old


def test_progress_made_with_other_code_is_not_mixed_in(setup, monkeypatch):
    tmp, wdir, space = setup
    tuner.main(args(wdir, space, tmp / "a", trials=3))
    monkeypatch.setattr(tuner, "code_fingerprint", lambda: "other code")
    with pytest.raises(SystemExit, match="code"):
        tuner.main(args(wdir, space, tmp / "a", trials=5))
    assert len(tuner.code_fingerprint()) == len("other code")      # the patch is what refused
    monkeypatch.undo()
    assert len(tuner.code_fingerprint()) == 64
