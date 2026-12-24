"""What the loader's workers compute once and share (slap2_f0.diskcache, train's --gfpinj_cache and --val_cache)."""

import os

import numpy as np
import pytest
import torch

from slap2_f0 import diskcache, focus, sessionmaps
from test_focus import _session as focus_session
from test_sessionmaps import texture, write_stats


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv(diskcache.ENV, str(tmp_path / "cache"))
    monkeypatch.setattr(sessionmaps, "_CACHE", type(sessionmaps._CACHE)())
    monkeypatch.setattr(focus, "_CACHE", type(focus._CACHE)())
    return tmp_path / "cache"


def three_trials(folder):
    folder.mkdir()
    img = texture()
    for t in (1, 2, 3):
        write_stats(folder / f"E1T{t}DMD1_REGSTATS-80Hz.h5", {
            "mean": np.roll(img, t - 1, 0), "n_valid": np.full(img.shape, 100.0 * t), "slow_rel": img * t})
    return sorted(folder.glob("*.h5"))


def test_session_maps_are_read_back(cache, tmp_path, monkeypatch):
    """Another process (here: an emptied memory) reads the same maps, weights and shifts without aligning or
    pooling again; a statistics file written anew gives new ones."""
    files = three_trials(tmp_path / "moco")
    names = ("mean", "slow_rel")
    first = sessionmaps.pooled(files, names)
    monkeypatch.setattr(sessionmaps, "shift_of", lambda *a, **k: pytest.fail("aligned again"))
    monkeypatch.setattr(sessionmaps, "moved", lambda *a, **k: pytest.fail("pooled again"))
    sessionmaps._CACHE.clear()
    again = sessionmaps.pooled(files, names)
    assert again["shape"] == first["shape"] and again["trials"] == 3 and again["pad"] == first["pad"]
    for k in names:
        np.testing.assert_array_equal(again["maps"][k], first["maps"][k])
        np.testing.assert_array_equal(again["den"][k], first["den"][k])
    for f in first["shifts"]:
        np.testing.assert_array_equal(again["shifts"][f], first["shifts"][f])
    monkeypatch.undo()
    monkeypatch.setenv(diskcache.ENV, str(cache))
    sessionmaps._CACHE.clear()
    img = texture()
    write_stats(files[2], {"mean": img, "n_valid": np.full(img.shape, 300.0), "slow_rel": img * 9})
    os.utime(files[2], ns=(1, 1))
    assert not np.array_equal(sessionmaps.pooled(files, names)["maps"]["slow_rel"], first["maps"]["slow_rel"],
                              equal_nan=True)


def test_an_unreadable_entry_is_made_again(cache, tmp_path):
    files = three_trials(tmp_path / "moco")
    first = sessionmaps.pooled(files, ("slow_rel",))["maps"]["slow_rel"]
    for f in cache.rglob("*.*"):
        f.write_bytes(b"cut off")
    sessionmaps._CACHE.clear()
    np.testing.assert_array_equal(sessionmaps.pooled(files, ("slow_rel",))["maps"]["slow_rel"], first)


def test_a_session_kept_from_relative_paths(cache, tmp_path, monkeypatch):
    """The kept session names its files so that a process in another folder pools further maps from them."""
    files = three_trials(tmp_path / "moco")
    monkeypatch.chdir(tmp_path)
    sessionmaps.pooled([f.relative_to(tmp_path) for f in files], ("mean",))
    sessionmaps._CACHE.clear()
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path / "other")
    monkeypatch.setattr(sessionmaps, "shift_of", lambda *a, **k: pytest.fail("aligned again"))
    assert "slow_rel" in sessionmaps.pooled(files, ("slow_rel",))["maps"]


def test_focus_statistic_is_read_back(cache, tmp_path, monkeypatch):
    focus_session(tmp_path / "moco")
    stem = sorted((tmp_path / "moco").glob("*_ALIGNMENTDATA.h5"))[0].name[: -len("_ALIGNMENTDATA.h5")]
    loss, hz, src = focus.trial_path_loss(tmp_path / "moco", stem)
    assert src == "movie"
    focus._CACHE.clear()
    monkeypatch.setattr(focus, "focus_statistics", lambda *a: pytest.fail("computed again"))
    np.testing.assert_array_equal(focus.trial_path_loss(tmp_path / "moco", stem)[0], loss)


def test_no_cache_without_the_variable(tmp_path, monkeypatch):
    monkeypatch.delenv(diskcache.ENV, raising=False)
    monkeypatch.setattr(sessionmaps, "_CACHE", type(sessionmaps._CACHE)())
    sessionmaps.pooled(three_trials(tmp_path / "moco"), ("mean",))
    assert [p.name for p in tmp_path.iterdir()] == ["moco"]


class Counted(torch.utils.data.Dataset):
    def __init__(self):
        self.made = []

    def __len__(self):
        return 3

    def __getitem__(self, i):
        self.made.append(i)
        return {"movie": torch.full((2, 3), float("nan") if i == 1 else i), "kind": torch.tensor(i, dtype=torch.uint8)}


def test_kept_items(tmp_path):
    """The items come back as they were, made once; nothing is kept on a disk that is nearly full."""
    ds = Counted()
    kept = diskcache.KeptItems(ds, tmp_path / "kept", min_free_gb=0)
    first, again = [kept[i] for i in range(3)], [kept[i] for i in range(3)]
    assert ds.made == [0, 1, 2] and len(kept) == 3
    for a, b in zip(first, again):
        assert set(a) == set(b)
        for k in a:
            assert a[k].dtype == b[k].dtype
            np.testing.assert_array_equal(a[k].numpy(), b[k].numpy())
    full = diskcache.KeptItems(ds, tmp_path / "full", min_free_gb=1e9)
    full[0], full[0]
    assert ds.made == [0, 1, 2, 0, 0] and not list((tmp_path / "full").glob("*"))


@pytest.mark.parametrize("content", [b"", b"cut off", b"\x80\x02garbage"])
def test_an_unreadable_window_is_made_again(tmp_path, content):
    ds = Counted()
    kept = diskcache.KeptItems(ds, tmp_path, min_free_gb=0)
    (tmp_path / "2.pt").write_bytes(content)
    assert kept[2]["kind"] == 2 and kept[2]["kind"] == 2 and ds.made == [2]


def test_a_folder_that_cannot_be_made_costs_only_the_time_saved(tmp_path):
    (tmp_path / "file").write_bytes(b"")
    ds = Counted()
    kept = diskcache.KeptItems(ds, tmp_path / "file" / "kept", min_free_gb=0)
    assert kept[0]["kind"] == 0 and kept[0]["kind"] == 0 and ds.made == [0, 0]


@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_publish_leaves_nothing_behind_when_it_fails(tmp_path, error):
    def fails(f):
        f.write(b"half")
        raise error("disk full")

    diskcache.publish(tmp_path / "a.npy", fails)
    assert not list(tmp_path.iterdir())


def test_training_with_the_shared_and_the_validation_cache(tmp_path, capsys):
    """--fill_cache makes every entry before training, --cache_from starts from them, and validation windows that
    are kept (--val_cache) give the scores of windows made anew."""
    import csv

    from slap2_f0.cli import main
    from test_gfpinject import SESSION, write_field
    from test_mixdata import MODEL, SESSIONS, make_data

    data, reg, lays, _ = make_data(tmp_path, gfp=False)
    root = tmp_path / "gfpreg" / SESSION / "motion_correction"
    for t in (4, 5):
        write_field(root, stem=f"E1T{t}DMD1", seed=t)
    args = ["--shares", "real=0.4,gfpinj=0.3,virtual=0.3", "--regstats", f"{reg},{tmp_path / 'gfpreg'}", "--layouts",
            str(lays), "--gfpinj_root", str(tmp_path / "gfpreg"), "--gfpinj_holdout", "5", "--gfpinj_discards",
            "recnegerr", "--val_sessions", SESSIONS[3], "--stats_width", "4", "--session_maps", "--steps", "2",
            "--val_every", "2", "--val_per_trial", "4", "--device", "cpu"] + MODEL
    main(["train", str(data), "--out", str(tmp_path / "a"), "--fill_cache", "2"] + args)
    log = capsys.readouterr().out
    assert "and 2 of 2 GFP fields" in log and "sessions' maps" in log and "validation took" in log
    made = {p.name for p in (tmp_path / "a" / "gfpinj_cache").rglob("*")}
    assert sum(n.endswith(".npz") for n in made) == 2 and "session.json" in made and "slow_rel.npy" in made
    assert not any(n.endswith(".tmp") for n in made)
    main(["train", str(data), "--out", str(tmp_path / "b"), "--cache_from", str(tmp_path / "a" / "gfpinj_cache"),
          "--val_cache", str(tmp_path / "val")] + args)
    assert {p.name for p in (tmp_path / "b" / "gfpinj_cache").rglob("*")} == made  # nothing had to be made again
    assert not any((tmp_path / "val").iterdir())  # removed at the end
    a, b = (list(csv.DictReader(open(tmp_path / d / "metrics.csv"))) for d in "ab")
    assert len(a) == len(b) == 2
    for ra, rb in zip(a, b):
        for k in ra:
            if k != "elapsed_s":
                assert float(ra[k]) == pytest.approx(float(rb[k]), rel=1e-5, abs=1e-6, nan_ok=True), k


def test_kept_windows_are_removed_when_the_first_validation_fails(tmp_path, monkeypatch):
    from slap2_f0 import train
    from slap2_f0.cli import main
    from test_mixdata import MODEL, SESSIONS, make_data

    data, reg, lays, _ = make_data(tmp_path, gfp=False)

    def fails(net, loader, *a, **k):
        next(iter(loader))
        if any((tmp_path / "val").rglob("*.pt")):  # the first of the sets whose windows are kept
            raise RuntimeError("stop here")
        return {}

    monkeypatch.setattr(train, "evaluate", fails)
    with pytest.raises(RuntimeError, match="stop here"):
        main(["train", str(data), "--out", str(tmp_path / "a"), "--shares", "real=0.5,virtual=0.5", "--regstats",
              str(reg), "--layouts", str(lays), "--val_sessions", SESSIONS[3], "--stats_width", "4", "--steps", "2",
              "--val_every", "2", "--val_cache", str(tmp_path / "val"), "--device", "cpu"] + MODEL)
    assert not any((tmp_path / "val").iterdir())


def test_a_file_of_another_size_is_another_session(cache, tmp_path):
    """The size counts as well as the time: a file replaced with its time kept is read."""
    files = three_trials(tmp_path / "moco")
    first = sessionmaps.pooled(files, ("slow_rel",))["maps"]["slow_rel"]
    st, img = files[2].stat(), texture()
    write_stats(files[2], {"mean": np.roll(img, 2, 0), "n_valid": np.full(img.shape, 300.0), "slow_rel": img * 9,
                           "more": np.zeros((64, 64))})
    os.utime(files[2], ns=(st.st_atime_ns, st.st_mtime_ns))
    assert files[2].stat().st_size != st.st_size
    assert not np.array_equal(sessionmaps.pooled(files, ("slow_rel",))["maps"]["slow_rel"], first, equal_nan=True)


def test_fill_cache_stops_at_its_time(tmp_path, capsys):
    """No entry is started after --fill_minutes; what is left is counted and training goes on without it."""
    from slap2_f0.train import fill_cache
    from test_gfpinject import SESSION, write_field

    fl, _ = write_field(tmp_path / SESSION / "orig")
    fill_cache([fl] * 6, "recnegerr", tmp_path / "cache", None, (), 1, minutes=1e-6)
    log = capsys.readouterr().out
    assert "left to the windows that need them" in log and "of 6 GFP fields" in log
