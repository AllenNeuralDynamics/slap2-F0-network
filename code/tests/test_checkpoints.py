"""Released checkpoints by name: download once, sha256 check, cache; safe loading."""

import hashlib
import io
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from slap2_f0 import checkpoints as C
from slap2_f0 import cli
from slap2_f0.predict import load_checkpoint


@pytest.fixture
def fake_release(monkeypatch, tmp_path):
    """A released name 'tiny' whose download serves `payload`; counts downloads."""
    payload = b"checkpoint bytes" * 100
    served = {"data": payload, "n": 0}
    monkeypatch.setitem(C.RELEASED, "tiny", ("tag", "tiny.pt", hashlib.sha256(payload).hexdigest()))
    monkeypatch.setenv("SLAP2_F0_CKPT_CACHE", str(tmp_path / "cache"))

    def urlopen(address, timeout=None):
        assert address == f"{C.RELEASE_URL}/tag/tiny.pt"
        served["n"] += 1
        return io.BytesIO(served["data"])

    monkeypatch.setattr(C.urllib.request, "urlopen", urlopen)
    return served


def test_released_names_point_at_the_release():
    assert C.CURRENT == "iGluSnFR4f_80Hz_v3" and C.CURRENT in C.RELEASED
    for name, (tag, fname, digest) in C.RELEASED.items():
        assert fname == f"slap2_f0_{name}.pt" and len(digest) == 64
        assert C.url(name) == f"{C.RELEASE_URL}/{tag}/{fname}"
    assert {"iGluSnFR4s_80Hz_v1", "iGluSnFR4s_80Hz_v2"} <= set(C.RELEASED)  # iGluSnFR4s has its own network; the default stays iGluSnFR4f's


def test_download_is_checked_and_cached(fake_release, tmp_path):
    p = C.fetch("tiny")
    assert p == tmp_path / "cache" / "tiny.pt" and p.read_bytes() == fake_release["data"]
    assert C.resolve("tiny") == p and fake_release["n"] == 1  # the cached file is used
    p.write_bytes(b"damaged")  # a damaged cache is downloaded again
    assert C.fetch("tiny").read_bytes() == fake_release["data"] and fake_release["n"] == 2


def test_wrong_checksum_keeps_nothing(fake_release, tmp_path):
    fake_release["data"] = b"something else"
    with pytest.raises(RuntimeError, match="sha256"):
        C.fetch("tiny")
    assert not any((tmp_path / "cache").iterdir())  # neither the file nor a partial download


def test_failed_request_keeps_nothing(fake_release, tmp_path, monkeypatch):
    def refuse(address, timeout=None):
        raise OSError("no network")

    monkeypatch.setattr(C.urllib.request, "urlopen", refuse)
    with pytest.raises(OSError):
        C.fetch("tiny")
    assert not any((tmp_path / "cache").iterdir())


def test_concurrent_fetches_share_no_temporary_file(fake_release, tmp_path):
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(lambda _: C.fetch("tiny"), range(8)))
    assert set(paths) == {tmp_path / "cache" / "tiny.pt"} and paths[0].read_bytes() == fake_release["data"]
    assert [f.name for f in (tmp_path / "cache").iterdir()] == ["tiny.pt"]


def test_paths_win_and_unknown_names_fail(tmp_path):
    f = tmp_path / "s7_ft"
    f.write_bytes(b"x")
    assert C.resolve(f) == f  # an existing file is used as it is, even with a released name
    with pytest.raises(FileNotFoundError, match="s7_ft"):
        C.resolve(tmp_path / "missing.pt")
    with pytest.raises(KeyError):
        C.fetch("missing")


def test_cli_prints_the_path(fake_release, tmp_path, capsys):
    cli.main(["checkpoint", "tiny", "--dest", str(tmp_path / "here")])
    assert capsys.readouterr().out.strip() == str(tmp_path / "here" / "tiny.pt")


class _Runs:
    def __reduce__(self):
        return (print, ("code ran while loading",))


def test_load_checkpoint_refuses_code(tmp_path):
    f = tmp_path / "bad.pt"
    torch.save({"config": {}, "model": {}, "window": {}, "x": _Runs()}, f)
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(f, torch.device("cpu"))


def test_safe_torch_versions():
    assert C.torch_loads_safely("2.6.0+cu124") and C.torch_loads_safely("2.10.1") and C.torch_loads_safely("3.0")
    assert not C.torch_loads_safely("2.5.1") and not C.torch_loads_safely("2.4.1+cu121")


def test_old_torch_warns_for_files_but_not_for_checked_names(fake_release, tmp_path, monkeypatch):
    import slap2_f0.predict as P

    monkeypatch.setattr(P, "torch_loads_safely", lambda: False)
    f = tmp_path / "some.pt"
    f.write_bytes(b"not a checkpoint")
    with pytest.warns(UserWarning, match="CVE-2025-32434"), pytest.raises(Exception):
        load_checkpoint(f, torch.device("cpu"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tiny").write_bytes(b"a local file with a released name")  # used as it is, unchecked: warns
    with pytest.warns(UserWarning, match="CVE-2025-32434"), pytest.raises(Exception):
        load_checkpoint("tiny", torch.device("cpu"))
    (tmp_path / "tiny").unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(Exception) as e:  # the fake release serves bytes, not a checkpoint
            load_checkpoint("tiny", torch.device("cpu"))
        assert not isinstance(e.value, UserWarning)


def test_learning_rate_by_time():
    """--lr_by_time: the rate is at its end when the time is, however few steps were made; without it, by the steps."""
    from slap2_f0.train import lr_share

    assert lr_share(0, 1000, 100) == pytest.approx(0.01) and lr_share(1000, 1000, 100) == pytest.approx(0.1)
    assert lr_share(500, 1000, 100) == pytest.approx(0.55) == lr_share(500, 1000, 100, 0.3)
    assert lr_share(500, 1000, 100, 1.0) == pytest.approx(0.1) == lr_share(500, 1000, 100, 1.2)
