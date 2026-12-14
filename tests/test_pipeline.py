import json
import os
import pickle
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import anomaly_models as AM
import check_manifest as CM
import features as F
import terrain_models as TM

DATA = os.path.join(ROOT, "data")
_cache = {}


def _data():
    if "X" not in _cache:
        _cache["X"], _cache["M"] = F.load_dataset(DATA)
    return _cache["X"], _cache["M"]


def test_load_dataset_dir_and_file():
    X, M = _data()
    assert X.shape[1] == 42 and len(M) == len(X) and np.isfinite(X).all()
    X2, M2 = F.load_dataset(os.path.join(DATA, "dataset.csv"))
    assert np.array_equal(X, X2) and M[0] == M2[0]


def test_save_load_roundtrip_single_csv():
    X, M = _data()
    k = slice(0, 300)
    d = tempfile.mkdtemp()
    try:
        out = F.save_dataset(d, X[k], [dict(m) for m in M[k]])
        assert os.listdir(d) == [F.DATASET_CSV] and out == os.path.join(d, F.DATASET_CSV)
        X2, M2 = F.load_dataset(d)
        assert np.array_equal(X[k], X2)
        assert [m["session"] for m in M[k]] == [m["session"] for m in M2]
    finally:
        shutil.rmtree(d)


def test_dataset_rules():
    err, _, _ = CM.audit_dataset(DATA)
    assert not err, err


def test_session_folds_never_split_a_session():
    X, M = _data()
    ses = np.array([m["session"] for m in M]); y = np.array([m["terrain"] for m in M])
    G = TM.session_folds(ses, y, 10)
    for s in set(ses):
        assert len(set(G[ses == s])) == 1
    assert len(set(G)) == 10


def test_calib_groups_cover_train_once():
    X, M = _data()
    role, _ = AM.split(M)
    ses = np.array([m["session"] for m in M]); ter = np.array([m["terrain"] for m in M], dtype=object)
    tr = role == "train"
    gs = AM.calib_groups(ses, ter, tr, 7)
    flat = [s for g in gs for s in g]
    assert sorted(flat) == sorted(set(ses[tr])) and len(flat) == len(set(flat))


def test_export_roundtrip_matches_cpp():
    if not shutil.which("g++"):
        return
    import export_model as EM
    import verify_export as VE
    X, M = _data()
    fit = AM.fit_all(X, M, n_folds=5)
    b = AM.make_bundle(fit, 6.0)
    with tempfile.TemporaryDirectory() as td:
        bp, hp = os.path.join(td, "b.pkl"), os.path.join(td, "model_data.h")
        pickle.dump(b, open(bp, "wb"))
        EM.export(b, json.load(open(os.path.join(DATA, "motor_params.json"))), hp, json.load(open(os.path.join(DATA, "geometry.json"))), log=lambda *a: None)
        r = VE.verify(bp, DATA, hp, n_max=3000, log=lambda *a: None)
    assert r["pass"], r


def test_append_manifest_keeps_existing_header():
    import csv as _csv
    import pull_logs as PL
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "manifest_shadow.csv")
        row = dict(file="shadow/run_0031.bin", session_id="SH01", terrain="wood", fault="none", role="test", battery_v_start="11.80",
                   date="2026-12-14", notes="slot=0 shadow")
        PL.append_manifest(p, row, cols=PL.MANIFEST_COLS)
        rows = list(_csv.reader(open(p, encoding="utf-8")))
        assert rows[0] == PL.MANIFEST_COLS and rows[1][PL.MANIFEST_COLS.index("date")] == "2026-12-14"
        old = [c for c in PL.MANIFEST_COLS if c != "date"]
        p2 = os.path.join(td, "manifest_old.csv")
        with open(p2, "w", newline="", encoding="utf-8") as f:
            _csv.writer(f).writerow(old)
        PL.append_manifest(p2, dict(row, session_id="SH02"), cols=PL.MANIFEST_COLS)
        rows = list(_csv.reader(open(p2, encoding="utf-8")))
        assert rows[0] == old and rows[1][-1] == "slot=0 shadow" and len(rows[1]) == len(old)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("đạt", k)
