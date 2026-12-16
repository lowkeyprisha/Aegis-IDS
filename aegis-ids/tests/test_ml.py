import numpy as np
import pandas as pd
import pytest

from ml.backbones import make_backbone, torch_available
from ml.classifier import Layer1Classifier
from ml.data import generate_synthetic, iter_flows, load_cic_ids2017, mixed_stream
from ml.preprocess import Preprocessor
from ml.registry import ModelRegistry
from ml.schema import FEATURES, KNOWN_CLASSES, NORMAL, ZERO_DAY_CLASSES, family_of, is_malicious
from ml.train import resolve_backend, retrain_with_samples, train_initial


def test_synthetic_data_schema_and_determinism():
    a, b = generate_synthetic(n=700, seed=3), generate_synthetic(n=700, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert set(a.label) == set(KNOWN_CLASSES) and list(a[FEATURES].columns) == FEATURES
    assert np.isfinite(a[FEATURES].to_numpy()).all() and a.timestamp.is_monotonic_increasing
    assert a.flow_id.is_unique


def test_mixed_stream_contains_zero_days_and_flow_records():
    df = mixed_stream(400, seed=5)
    assert set(ZERO_DAY_CLASSES) <= set(df.label)
    flow = next(iter_flows(df))
    assert flow.true_label and "true_label" not in flow.model_dump() and set(flow.features) == set(FEATURES)


def test_generate_rejects_unknown_class():
    with pytest.raises(ValueError):
        generate_synthetic(counts={"NOT_A_CLASS": 5})


def test_cic_loader_maps_labels_and_cleans(tmp_path):
    df = generate_synthetic(counts={NORMAL: 5, "PORTSCAN": 5}, seed=1)
    raw = df[FEATURES].copy()
    raw.columns = [" " + c for c in raw.columns]  # the real CSVs have padded headers
    raw[" Label"] = ["BENIGN"] * 5 + ["PortScan"] * 5
    raw.loc[0, " Flow Bytes/s"] = np.inf
    path = tmp_path / "day.csv"
    raw.to_csv(path, index=False)
    out = load_cic_ids2017([path])
    assert len(out) == 9 and set(out.label) == {NORMAL, "PORTSCAN"}
    with pytest.raises(ValueError):
        pd.DataFrame({"x": [1]}).to_csv(tmp_path / "bad.csv", index=False) or load_cic_ids2017([tmp_path / "bad.csv"])


def test_taxonomy():
    assert family_of("KNOWN_ATTACK_SSH_PATATOR") == "BRUTE_FORCE" and family_of("FTP_PATATOR") == "BRUTE_FORCE"
    assert family_of("SLOW_RATE_DOS") == "SLOW_RATE_DOS" and family_of("NORMAL") == NORMAL
    assert is_malicious("DDOS") and not is_malicious("NORMAL") and not is_malicious("UNKNOWN")


def test_preprocessor_selects_features_and_roundtrips():
    df = generate_synthetic(n=1500, seed=2)
    y = pd.factorize(df.label)[0]
    pre = Preprocessor(FEATURES).fit(df, y)
    assert 8 <= len(pre.selected) <= len(FEATURES) and abs(sum(pre.importances.values()) - 1.0) < 1e-3
    x = pre.transform(df)
    assert x.shape == (len(df), len(pre.selected)) and x.min() >= -0.5 and x.max() <= 1.5
    np.testing.assert_allclose(Preprocessor.from_dict(pre.to_dict()).transform(df), x)
    with pytest.raises(ValueError):
        pre.transform(df.drop(columns=[FEATURES[0]]))


@pytest.fixture(scope="module")
def clf(trained_models_dir) -> Layer1Classifier:
    return ModelRegistry(trained_models_dir).active()[1]


def test_classifier_quality_on_known_classes(clf):
    test = generate_synthetic(n=1400, seed=55)
    m = clf.evaluate(test, test.label)
    assert m["macro_f1"] > 0.9 and m["known_rejected_as_unknown"] < 0.15


def test_open_set_rejects_clearly_novel_traffic(clf):
    weird = generate_synthetic(counts={"SSH_PATATOR": 50}, seed=9)
    weird["Destination Port"] = 31337.0
    weird["Flow Duration"] *= 400
    weird["Fwd Packet Length Mean"] = 1400.0
    preds = clf.predict_df(weird)
    assert np.mean([p.is_unknown for p in preds]) > 0.8
    assert all(p.label == "UNKNOWN" and p.closed_set_label in clf.classes for p in preds if p.is_unknown)
    assert all(0.0 <= p.confidence <= 1.0 for p in preds)


def test_predict_one_matches_batch(clf):
    df = generate_synthetic(n=70, seed=4)
    assert clf.predict_one(df.iloc[3][FEATURES].to_dict()) == clf.predict_df(df.iloc[[3]])[0]


def test_save_load_roundtrip(clf, tmp_path):
    clf.save(tmp_path / "m")
    again = Layer1Classifier.load(tmp_path / "m")
    df = generate_synthetic(n=140, seed=6)
    assert [p.label for p in again.predict_df(df)] == [p.label for p in clf.predict_df(df)]
    assert again.classes == clf.classes and again.pre.selected == clf.pre.selected


def test_needs_two_classes():
    df = generate_synthetic(counts={NORMAL: 50})
    with pytest.raises(ValueError):
        Layer1Classifier().fit(df, df.label)


def test_registry_versions_and_atomic_activation(tmp_path):
    reg = ModelRegistry(tmp_path)
    with pytest.raises(FileNotFoundError):
        reg.active()
    r1 = train_initial(reg, backend="xgb", n=1400, seed=1)
    r2 = train_initial(reg, backend="xgb", n=1400, seed=2, activate=False)
    assert (r1.version, r2.version) == ("v001", "v002") and reg.active_version() == "v001"
    assert reg.active()[0] == "v001"
    reg.activate("v002")
    assert reg.active()[0] == "v002"  # hot swap picked up without a restart
    assert [v["active"] for v in reg.list_versions()] == [False, True]
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(FileNotFoundError):
        reg.activate("v999")


def _samples(cls: str, label: str, n: int, seed: int = 31) -> list[dict]:
    df = generate_synthetic(counts={cls: n}, seed=seed)
    return [{"flow_id": r["flow_id"], "label": label, "features": {f: r[f] for f in FEATURES}} for r in df.to_dict("records")]


def test_retrain_adds_new_class_and_swaps(tmp_path):
    reg = ModelRegistry(tmp_path)
    train_initial(reg, backend="xgb", n=3500, seed=1)
    res = retrain_with_samples(reg, _samples("FTP_PATATOR", "BRUTE_FORCE", 80), min_per_class=30)
    assert res.accepted and res.version == "v002" and res.parent == "v001" and res.new_classes == ["BRUTE_FORCE"]
    version, clf = reg.active()
    assert version == "v002" and "BRUTE_FORCE" in clf.classes
    fresh = generate_synthetic(counts={"FTP_PATATOR": 60}, seed=77)
    assert np.mean([p.label == "BRUTE_FORCE" for p in clf.predict_df(fresh)]) > 0.6
    assert reg.list_versions()[1]["parent"] == "v001"


def test_retrain_waits_for_enough_samples(tmp_path):
    reg = ModelRegistry(tmp_path)
    train_initial(reg, backend="xgb", n=1400, seed=1)
    res = retrain_with_samples(reg, _samples("FTP_PATATOR", "BRUTE_FORCE", 5), min_per_class=30)
    assert not res.accepted and reg.active_version() == "v001"


def test_retrain_rejected_when_known_classes_degrade(tmp_path):
    reg = ModelRegistry(tmp_path)
    train_initial(reg, backend="xgb", n=3500, seed=1)
    poison = _samples("PORTSCAN", "NORMAL", 3000)  # mislabelled attack traffic
    res = retrain_with_samples(reg, poison, max_f1_drop=0.02)
    assert not res.accepted and "Rejected" in res.reason and reg.active_version() == "v001"


def test_backend_resolution():
    assert resolve_backend("xgb") == "xgb"
    assert resolve_backend("gru") == ("gru" if torch_available() else "xgb")
    with pytest.raises(ValueError):
        make_backbone("svm")


@pytest.mark.skipif(not torch_available(), reason="PyTorch not installed")
def test_gru_backend_trains_and_roundtrips(tmp_path):
    df = generate_synthetic(n=3500, seed=8)
    clf = Layer1Classifier(backend="gru").fit(df, df.label)
    assert clf.evaluate(df, df.label)["macro_f1"] > 0.9
    clf.save(tmp_path / "g")
    again = Layer1Classifier.load(tmp_path / "g")
    assert [p.closed_set_label for p in again.predict_df(df.head(50))] == [p.closed_set_label for p in clf.predict_df(df.head(50))]


def test_cic2018_headers_and_labels_are_mapped(tmp_path):
    from ml.schema import CIC2018_COLUMN_MAP

    df = generate_synthetic(counts={NORMAL: 4, "SSH_PATATOR": 4}, seed=1)
    raw = df[FEATURES].rename(columns={v: k for k, v in CIC2018_COLUMN_MAP.items()})
    raw["Label"] = ["Benign"] * 4 + ["SSH-Bruteforce"] * 4
    raw.to_csv(tmp_path / "d.csv", index=False)
    out = load_cic_ids2017([tmp_path / "d.csv"])
    assert len(out) == 8 and set(out.label) == {NORMAL, "SSH_PATATOR"}
