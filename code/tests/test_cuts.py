"""Context across the cuts of continuous recordings: which trial ends are cuts, the offset of the neighbouring
trials' grids, and predict-registered reading on through them while real trial boundaries stay as they were."""

from dataclasses import asdict

import h5py
import numpy as np
import pytest
import torch
from scipy import ndimage

pytest.importorskip("giant_python")  # the trial tables

from giant_python.io.hdf5 import save_struct_h5  # noqa: E402

from slap2_f0 import cuts  # noqa: E402
from slap2_f0.cli import main  # noqa: E402

T, R, C = 160, 24, 26


def table(folder, names, first, last):
    save_struct_h5(folder / "trial_table.h5", {
        "datadr": "x", "savedr": "y", "filename": np.array(names, dtype=object), "epoch": np.ones((len(names), len(names[0]))),
        "slap2_info": {"first_line": np.array(first, float), "last_line": np.array(last, float)}})
    return folder / "trial_table.h5"


def test_which_ends_are_cuts(tmp_path):
    """Trials of one recording file whose lines follow on are cuts; files of their own are real boundaries."""
    cont = table(tmp_path, [["a_DMD1-CYCLE-000000.dat"] * 3, ["a_DMD2-CYCLE-000000.dat"] * 3],
                 [[1, 1000, 2000]] * 2, [[1000, 2000, 3000]] * 2)
    got = cuts.table_cuts(cont)
    assert got[(1, 1)] == {"before": None, "after": 2} and got[(2, 2)] == {"before": 1, "after": 3}
    assert got[(1, 3)] == {"before": 2, "after": None}
    (tmp_path / "b").mkdir()
    trials = table(tmp_path / "b", [[f"a_DMD1-TRIAL{k:06d}.dat" for k in (1, 2)]], [[1, 1]], [[1000, 1000]])
    assert cuts.table_cuts(trials) == {}
    (tmp_path / "c").mkdir()
    gap = table(tmp_path / "c", [["a.dat", "a.dat"]], [[1, 1500]], [[1000, 2500]])  # lines missing between them
    assert cuts.table_cuts(gap) == {}


def test_trial_table_read_with_h5py(tmp_path):
    """The trial table is read with h5py alone, as GIAnT-Python's load_struct_h5 reads it: a row-major table as
    GIAnT-Python writes it and a column-major one as MATLAB writes it give the same cuts."""
    from giant_python.io.hdf5 import load_struct_h5

    names = [["a_DMD1-CYCLE-000000.dat"] * 3, ["a_DMD2-CYCLE-000000.dat"] * 3]
    first, last = [[1, 1000, 2000]] * 2, [[1000, 2000, 3000]] * 2
    rm = table(tmp_path, names, first, last)
    got = cuts.read_table(rm, ["filename", "slap2_info/first_line", "nothing"])
    ref = load_struct_h5(rm)
    np.testing.assert_array_equal(got["filename"], ref["filename"])
    np.testing.assert_array_equal(got["slap2_info/first_line"], ref["slap2_info"]["first_line"])
    assert got["nothing"] is None
    cm = tmp_path / "matlab.h5"
    with h5py.File(cm, "w") as f:  # MATLAB's writer: no row_major flag, 2-D datasets transposed
        f["filename"] = np.array(names, dtype=object).astype("S").T
        f["slap2_info/first_line"] = np.array(first, float).T
        f["slap2_info/last_line"] = np.array(last, float).T
        f["motion_correction/registration_failed"] = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]).T
    assert cuts.table_cuts(cm) == cuts.table_cuts(rm)
    assert cuts.failed_in(cm) == {(1, 3)}
    assert cuts.failed_in(rm) == set()


def tissue(shape, seed=0):
    g = np.random.default_rng(seed)
    return ndimage.gaussian_filter(g.standard_normal(shape), 1.5) * 8 + 40


def write_trial(moco, stem, movie, motion, lines=None, fmt="h5"):
    """A registered movie (one channel; pages (cols, rows); HDF5 or TIFF) and its alignment file (with the frames'
    recording lines, ``DSframes``, if given)."""
    pages = np.ascontiguousarray(movie.transpose(0, 2, 1)).astype(np.float32)
    if fmt == "h5":
        with h5py.File(moco / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5", "w") as f:
            f.create_dataset("data", data=pages, chunks=(1,) + pages.shape[1:], compression="gzip")
    else:
        import tifffile

        tifffile.imwrite(moco / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.tif", pages)
    with h5py.File(moco / f"{stem}_ALIGNMENTDATA.h5", "w") as f:
        f["numChannels"] = np.array([[1.0]])
        f["alignHz"] = np.array([[80.0]])
        f["recNegErr"] = np.zeros((1, len(movie)))
        f["motionDSr"], f["motionDSc"] = motion[:, 0][None], motion[:, 1][None]
        if lines is not None:
            f["DSframes"] = np.asarray(lines, float)[None]


def continuous(tmp_path, shift=(0.6, -1.1), files=("r_DMD1-CYCLE-000000.dat",) * 2, fmt="h5", shared=False):
    """Two trials cut from one recording of a still tissue: the second registered on a grid offset by ``shift``
    (a point at i on the first's grid is at i + shift on the second's), its motion saying so; frames every 128
    recording lines (``shared``: the second trial's first frame is the first's last one, at the same line); the
    second trial's movie as ``fmt``."""
    moco = tmp_path / "s" / "motion_correction"
    moco.mkdir(parents=True)
    g = np.random.default_rng(1)
    big = tissue((R + 20, C + 20))
    rows = []
    for k, s in enumerate(((0.0, 0.0), shift)):
        img = ndimage.shift(big, s, order=3)[10:10 + R, 10:10 + C]  # content of i at i + s
        movie = g.poisson(np.broadcast_to(img, (T, R, C))).astype(np.float32)
        motion = np.tile(-np.asarray(s, float), (T, 1))  # m1(end) - m2(start) = s
        start = 1 + k * (T - (1 if shared else 0)) * 128
        write_trial(moco, f"E1T{k + 1}DMD1", movie, motion, lines=start + 128 * np.arange(T),
                    fmt=fmt if k else "h5")
        rows.append(img)
    table(tmp_path / "s", [list(files)], [[1, 5000]], [[5000, 10000]])
    return moco, rows


def test_context_frames_respect_the_cut_and_the_discards(tmp_path):
    """A frame both trials hold is not taken twice; the neighbour's initial discard applies to its context; a
    TIFF neighbour is read like an HDF5 one."""
    moco, _ = continuous(tmp_path, shared=True, fmt="tif")
    nb = cuts.neighbours(moco, "E1T1DMD1", tmp_path / "s" / "trial_table.h5")[0]
    assert nb.movie.suffix == ".tif" and nb.limit == 1 + 128 * (T - 1)
    got = cuts.edge_frames(moco, nb, 10, rule="recnegerr")
    with h5py.File(moco / "E1T2DMD1_ALIGNMENTDATA.h5") as f:
        lines = f["DSframes"][0]
    import tifffile

    raw = tifffile.imread(moco / "E1T2DMD1_REGISTERED_DOWNSAMPLED-80Hz.tif").transpose(0, 2, 1)
    want = cuts.moved_frames(raw[1:11].astype(np.float32), nb.shift)  # the shared frame (index 0) left out
    assert lines[0] == nb.limit
    np.testing.assert_allclose(got["movie"], want, equal_nan=True)
    late = cuts.edge_frames(moco, nb, 10, rule="recnegerr", discard_initial_s=0.05)  # 4 frames at 80 Hz
    assert late["discard"][:3].all() and not late["discard"][5:].any()
    assert np.isnan(late["movie"][:3]).all()


def test_neighbours_and_their_frames(tmp_path):
    """The neighbour's grid offset from the two registrations' motion, its frames next to the cut moved onto the
    trial's grid: they show the trial's tissue."""
    moco, imgs = continuous(tmp_path)
    nb1 = cuts.neighbours(moco, "E1T1DMD1", tmp_path / "s" / "trial_table.h5")
    nb2 = cuts.neighbours(moco, "E1T2DMD1", tmp_path / "s" / "trial_table.h5")
    assert [n.side for n in nb1] == ["after"] and [n.side for n in nb2] == ["before"]
    np.testing.assert_allclose(nb1[0].shift, (0.6, -1.1))
    np.testing.assert_allclose(nb2[0].shift, (-0.6, 1.1))
    got = cuts.edge_frames(moco, nb1[0], 150, rule="recnegerr")  # many frames: the photon noise averages out
    assert got["movie"].shape == (150, R, C) and not got["discard"].any()
    inner = (slice(3, R - 3), slice(3, C - 3))
    mean = np.nanmean(got["movie"], 0)
    assert np.corrcoef(mean[inner].ravel(), imgs[0][inner].ravel())[0, 1] > 0.95  # the first trial's tissue
    with h5py.File(moco / "E1T2DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5") as f:
        raw = np.nanmean(f["data"][:150].transpose(0, 2, 1), 0)  # the neighbour's frames where they are
    assert (np.corrcoef(mean[inner].ravel(), imgs[0][inner].ravel())[0, 1]
            > np.corrcoef(raw[inner].ravel(), imgs[0][inner].ravel())[0, 1])  # better than unmoved
    assert cuts.neighbours(moco, "E1T1DMD1", tmp_path / "nowhere.h5") == []
    # a neighbour the trial table marks as failed to register is no context, though its files are there
    save_struct_h5(tmp_path / "s" / "failed.h5", {
        "filename": np.array([["r_DMD1-CYCLE-000000.dat"] * 2], dtype=object),
        "slap2_info": {"first_line": np.array([[1.0, 5000.0]]), "last_line": np.array([[5000.0, 10000.0]])},
        "motion_correction": {"registration_failed": np.array([[0.0, 1.0]])}})
    assert cuts.neighbours(moco, "E1T1DMD1", tmp_path / "s" / "failed.h5") == []
    assert [n.side for n in cuts.neighbours(moco, "E1T2DMD1", tmp_path / "s" / "failed.h5")] == ["before"]


def ckpt(tmp_path):
    from slap2_f0.data import WindowConfig
    from slap2_f0.model import ModelConfig, SlabBlindSpotNet
    from test_model_stats import activate

    torch.manual_seed(5)
    cfg = ModelConfig(gap=2, width=4, temporal_dilations=[1, 2, 4], spatial_dilations=[1, 1, 1], full_res_blocks=1,
                      window_reach=6, checkpoint=False, fuse_blocks=1)
    model = SlabBlindSpotNet(cfg).eval()
    activate(model)
    wcfg = WindowConfig(out_frames=16, out_px=8, t_reach=cfg.gap + 1 + cfg.temporal_reach, s_reach=cfg.spatial_reach)
    path = tmp_path / "ck.pt"
    torch.save({"model": model.state_dict(), "config": asdict(cfg), "window": asdict(wcfg), "step": 3}, path)
    return path, wcfg.t_reach


@pytest.mark.parametrize("fast", [False, True])
def test_predict_registered_reads_through_cuts(tmp_path, fast):
    """With --through_cuts the trial's last frames see the next trial's first ones (its baselines there change,
    the rest stay as they were), the file records it, and both engines agree; at real trial boundaries (a file
    per trial) nothing changes."""
    moco, _ = continuous(tmp_path)
    ck, reach = ckpt(tmp_path)
    common = ["predict-registered", str(moco), "--ckpt", str(ck), "--device", "cpu", "--out_frames", "48",
              "--motion_discards", "recnegerr", "--files", "E1T1DMD1_REGISTERED"] + (["--fast"] if fast else [])
    main(common + ["--out", str(tmp_path / "plain")])
    main(common + ["--out", str(tmp_path / "cuts"), "--through_cuts"])
    with h5py.File(tmp_path / "plain" / "E1T1DMD1_BASELINE-80Hz.h5") as f:
        a = f["baseline"][()].astype(np.float32)
    with h5py.File(tmp_path / "cuts" / "E1T1DMD1_BASELINE-80Hz.h5") as f:
        b = f["baseline"][()].astype(np.float32)
        assert f.attrs["through_cuts"] == "after" and b.shape == a.shape
    ok = np.isfinite(a) & np.isfinite(b)
    far = slice(0, T - reach - 2)
    np.testing.assert_allclose(a[far][ok[far]], b[far][ok[far]], rtol=2 ** -10, atol=1e-6)  # beyond the cut's reach: as before
    assert np.abs(a - b)[T - 4:][ok[T - 4:]].max() > 1e-3  # the last frames now see the next trial
    if fast:  # the stream engine gives the tiles' baselines through the cut too
        main(common[:-1] + ["--out", str(tmp_path / "cuts_tiles"), "--through_cuts"])
        with h5py.File(tmp_path / "cuts_tiles" / "E1T1DMD1_BASELINE-80Hz.h5") as f:
            c = f["baseline"][()].astype(np.float32)
        np.testing.assert_allclose(b[ok], c[ok], rtol=2 ** -10, atol=1e-6)
    # a file per trial: real boundaries, nothing read through them
    other = tmp_path / "o"
    other.mkdir()
    moco2, _ = continuous(other, files=("r_DMD1-TRIAL000001.dat", "r_DMD1-TRIAL000002.dat"))
    main(["predict-registered", str(moco2), "--ckpt", str(ck), "--device", "cpu", "--out_frames", "48",
          "--motion_discards", "recnegerr", "--files", "E1T1DMD1_REGISTERED", "--out", str(other / "cuts"),
          "--through_cuts"])
    with h5py.File(other / "cuts" / "E1T1DMD1_BASELINE-80Hz.h5") as f:
        assert "through_cuts" not in f.attrs
    with pytest.raises(SystemExit, match="no trial table"):
        main(common + ["--out", str(tmp_path / "x"), "--through_cuts", "--trial_table", str(tmp_path / "none.h5")])


@pytest.mark.parametrize("files", ["one recording", "a file per trial"])
def test_gfpinj_windows_read_through_cuts(tmp_path, files):
    """Loader windows that run past a trial's end read on into the next trial's frames at a cut of one recording
    (fewer missing frames than without --through_cuts), and into missing frames at a real boundary."""
    from slap2_f0 import gfpinject as gi
    from slap2_f0.data import WindowConfig
    from test_gfpinject import SESSION, write_field

    sess = tmp_path / SESSION
    moco = sess / "motion_correction"
    write_field(moco, stem="E1T4DMD1", seed=0)
    write_field(moco, stem="E1T5DMD1", seed=1)
    names = ([["r_DMD1-CYCLE-000000.dat"] * 5] if files == "one recording"
             else [[f"r_DMD1-TRIAL{k:06d}.dat" for k in range(1, 6)]])
    table(sess, names, [[1, 1000, 2000, 3000, 4000]], [[1000, 2000, 3000, 4000, 5000]])
    fields = sorted(gi.find_fields([tmp_path]), key=lambda f: f.trial)  # trials 4 and 5, both of this split
    assert [f.trial for f in fields] == [4, 5] and fields[0].table.endswith("trial_table.h5")
    cfg = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4, edge_frac=1.0, edge_frames=4)
    missing = {}
    for through in (False, True):
        ds = gi.GFPInjectDataset(fields, cfg, gi.InjectConfig(), length=24, per_trial=24, rule="recnegerr",
                                 map_names=(), flip="none", through_cuts=through, cache=str(tmp_path / "cache"))
        valid = np.ones((16, 16), bool)
        ext = ds._through_cuts(fields[0], (2, 18, 3, 19), valid) if through else {}
        if through and files == "one recording":
            # the input's reach past the furthest output frame a window may hold
            assert set(ext) == {"after"}
            assert ext["after"]["movie"].shape[0] == cfg.t_reach + max((cfg.out_frames + 1) // 2, cfg.edge_frames)
            odd = gi.GFPInjectDataset(fields, WindowConfig(out_frames=33, out_px=8, t_reach=20, s_reach=4),
                                      gi.InjectConfig(), length=2, rule="recnegerr", map_names=(), through_cuts=True,
                                      cache=str(tmp_path / "cache"))
            # the sampler's earliest output starts ceil(33 / 2) = 17 frames before the trial: 37 frames of input
            assert odd._through_cuts(fields[0], (2, 18, 3, 19), valid)["after"]["movie"].shape[0] == 37
            alone = gi.GFPInjectDataset(fields[:1], cfg, gi.InjectConfig(), length=2, rule="recnegerr", map_names=(),
                                        through_cuts=True, cache=str(tmp_path / "cache"))
            assert alone._through_cuts(fields[0], (2, 18, 3, 19), valid) == {}  # trial 5 not of its split
        else:
            assert not ext
        gaps = 0
        for i in range(24):
            it = ds[i]
            whole = ~torch.isfinite(it["movie"]).flatten(1).any(1)  # frames without any data
            gaps += int(whole.sum())
            torch.testing.assert_close(torch.isfinite(it["movie"]), torch.isfinite(it["pair_movie"]) if "pair_movie"
                                       in it else torch.isfinite(it["movie"]))
        missing[through] = gaps
    if files == "one recording":
        assert missing[True] < missing[False]
    else:
        assert missing[True] == missing[False]
        return
    # with per-frame variance factors: the neighbour's frames take the trial's mean factor wherever they have data
    for f in fields:
        with h5py.File(f.movie, "r") as m:
            pages = m["data"].shape
        with h5py.File(f.adata, "a") as a:
            a["slap2/varFacDS"] = np.full(pages, 2.0, np.float32)
    cfg_fv = WindowConfig(out_frames=32, out_px=8, t_reach=20, s_reach=4, edge_frac=1.0, edge_frames=4,
                          frame_varfac=True)
    ds = gi.GFPInjectDataset(fields, cfg_fv, gi.InjectConfig(), length=24, per_trial=24, rule="recnegerr",
                             map_names=(), flip="both", through_cuts=True, cache=str(tmp_path / "cache_fv"))
    crossed = 0
    for i in range(24):
        it = ds[i]
        assert it["varfac"].ndim == 3
        has = torch.isfinite(it["movie"])
        torch.testing.assert_close(it["varfac"] > 0, has)
        level = it["varfac"][has]
        torch.testing.assert_close(level, torch.full_like(level, float(level[0])))  # one level, own frames or not
        crossed += int(has[-1].any())  # the window's last frame lies past the trial's end, in the neighbour
    assert crossed > 0


def test_frame_varfac_units_through_cuts(tmp_path):
    """The neighbours' frames take the trial's mean variance factor in the units of the trial's per-frame buffer:
    normalised when prepare_unit made it (ready), raw otherwise."""
    from slap2_f0.registered import ArrayTrial, extend_through_cuts

    moco, _ = continuous(tmp_path)
    table_path = tmp_path / "s" / "trial_table.h5"
    movie = np.asarray(h5py.File(moco / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5")["data"][()]).transpose(0, 2, 1)
    vf = np.full((R, C), 2.0, np.float32)
    for ready in (True, False):
        tr = ArrayTrial(movie.astype(np.float32), np.ones((R, C), bool), np.zeros(T, bool), vf,
                        frame_varfac=np.full((T, R, C), 3.0 if not ready else 1.5, np.float32))
        tr.frame_varfac_ready = ready
        own, sides = extend_through_cuts(tr, moco, "E1T1DMD1", table_path, 12, rule="recnegerr")
        assert sides == ["after"] and own == (0, T)
        ext = tr._f["varfac"][T:]
        want = np.broadcast_to(tr.varfac if ready else tr.varfac * tr.varfac_ref, ext.shape)
        has = np.isfinite(tr._f["movie"][0][T:])  # 0 where the neighbour has no data, as in the trial's own frames
        assert has.mean() > 0.5 and not has.all()
        np.testing.assert_allclose(ext[has], want[has], rtol=1e-6)
        assert (ext[~has] == 0).all()


def test_edge_frames_without_motion(tmp_path):
    """A neighbour whose alignment file has no motion gives zero sub-pixel features for its context frames."""
    moco, _ = continuous(tmp_path)
    nb = cuts.neighbours(moco, "E1T1DMD1", tmp_path / "s" / "trial_table.h5")[0]
    with h5py.File(moco / "E1T2DMD1_ALIGNMENTDATA.h5", "r+") as f:
        del f["motionDSr"]
    got = cuts.edge_frames(moco, nb, 10, rule="recnegerr")
    assert got["movie"].shape[0] == 10
    np.testing.assert_array_equal(got["subpixel"], np.zeros((10, 2), np.float32))
