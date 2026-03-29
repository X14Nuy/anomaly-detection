import json
import importlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rrcf
from pysad.models.xstream import xStream
from river import anomaly as river_anomaly
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


SEED = 42
RNG = np.random.default_rng(SEED)


@dataclass
class DatasetSplit:
    name: str
    x_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


def _as_float_matrix(df: pd.DataFrame) -> np.ndarray:
    out = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out.astype(np.float32).to_numpy()


def _standardize(x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(x_train, axis=0)
    sigma = np.std(x_train, axis=0)
    sigma[sigma < 1e-6] = 1.0
    return (x_train - mu) / sigma, (x_test - mu) / sigma


def _make_split(name: str, x_benign: np.ndarray, x_attack: np.ndarray) -> DatasetSplit:
    max_train_benign = 5000
    max_test_per_class = 5000

    train_benign = min(max_train_benign, max(200, int(0.6 * len(x_benign))))
    test_benign = min(max_test_per_class, len(x_benign) - train_benign)
    test_attack = min(max_test_per_class, len(x_attack))

    if test_benign < 100 or test_attack < 100:
        raise RuntimeError(
            f"{name}: data too small after split. "
            f"benign={len(x_benign)}, attack={len(x_attack)}, "
            f"train_benign={train_benign}, test_benign={test_benign}, test_attack={test_attack}"
        )

    x_train = x_benign[:train_benign]
    x_test = np.vstack(
        [
            x_benign[train_benign : train_benign + test_benign],
            x_attack[:test_attack],
        ]
    )
    y_test = np.concatenate(
        [
            np.zeros(test_benign, dtype=np.int32),
            np.ones(test_attack, dtype=np.int32),
        ]
    )

    x_train, x_test = _standardize(x_train, x_test)
    return DatasetSplit(name=name, x_train=x_train, x_test=x_test, y_test=y_test)


def load_nbaiot(base_dir: Path) -> DatasetSplit:
    benign_path = base_dir / "nbaiot" / "Danmini_benign_traffic.csv"
    attack_path = base_dir / "nbaiot" / "Danmini_gafgyt_combo.csv"

    benign_df = pd.read_csv(benign_path, nrows=12000)
    attack_df = pd.read_csv(attack_path, nrows=8000)
    return _make_split("N-BaIoT", _as_float_matrix(benign_df), _as_float_matrix(attack_df))


def load_iot23(base_dir: Path) -> DatasetSplit:
    parquet_path = base_dir / "iot23" / "iot23_mincols.parquet"
    df = pd.read_parquet(parquet_path)

    if "label" not in df.columns:
        raise RuntimeError("IoT-23 parquet missing 'label' column.")

    y = (df["label"].astype(str).str.lower() != "benign").astype(np.int32).to_numpy()
    x_df = df.drop(columns=["label"])

    cat_cols = [c for c in x_df.columns if x_df[c].dtype == "object"]
    if cat_cols:
        x_df = pd.get_dummies(x_df, columns=cat_cols, dummy_na=True)

    x_all = _as_float_matrix(x_df)
    x_benign = x_all[y == 0]
    x_attack = x_all[y == 1]
    return _make_split("IoT-23", x_benign, x_attack)


def load_ciciot2023(base_dir: Path) -> DatasetSplit:
    benign_path = base_dir / "ciciot2023" / "BenignTraffic3.pcap.csv"
    attack_path = base_dir / "ciciot2023" / "DDoS-UDP_Fragmentation12.pcap.csv"

    benign_df = pd.read_csv(benign_path, nrows=12000)
    attack_df = pd.read_csv(attack_path, nrows=8000)

    for col in ["label", "Label"]:
        if col in benign_df.columns:
            benign_df = benign_df.drop(columns=[col])
        if col in attack_df.columns:
            attack_df = attack_df.drop(columns=[col])

    return _make_split("CICIoT2023", _as_float_matrix(benign_df), _as_float_matrix(attack_df))


def _scores_to_metrics(y_true: np.ndarray, scores: np.ndarray, ref_scores: np.ndarray) -> dict:
    threshold = float(np.quantile(ref_scores, 0.95))
    y_pred = (scores >= threshold).astype(np.int32)

    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "f1_at_p95_benign": float(f1_score(y_true, y_pred)),
        "threshold_p95_benign": threshold,
        "mean_score_benign": float(np.mean(scores[y_true == 0])),
        "mean_score_attack": float(np.mean(scores[y_true == 1])),
    }


def run_river_hst(split: DatasetSplit) -> dict:
    model = river_anomaly.HalfSpaceTrees(
        n_trees=25,
        height=8,
        window_size=250,
        seed=SEED,
    )

    t0 = time.perf_counter()
    for x in split.x_train:
        model.learn_one({i: float(v) for i, v in enumerate(x)})
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    ref_scores = np.array([model.score_one({i: float(v) for i, v in enumerate(x)}) for x in split.x_train], dtype=np.float64)
    scores = np.array([model.score_one({i: float(v) for i, v in enumerate(x)}) for x in split.x_test], dtype=np.float64)
    score_time = time.perf_counter() - t1

    out = _scores_to_metrics(split.y_test, scores, ref_scores)
    out["fit_seconds"] = fit_time
    out["score_seconds"] = score_time
    return out


def run_pysad_xstream(split: DatasetSplit) -> dict:
    model = xStream(
        num_components=min(80, max(20, split.x_train.shape[1])),
        n_chains=35,
        depth=15,
        window_size=25,
    )

    t0 = time.perf_counter()
    for x in split.x_train:
        model.fit_partial(x)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    ref_scores = np.array([float(np.ravel(model.score_partial(x))[0]) for x in split.x_train], dtype=np.float64)
    scores = np.array([float(np.ravel(model.score_partial(x))[0]) for x in split.x_test], dtype=np.float64)
    score_time = time.perf_counter() - t1

    out = _scores_to_metrics(split.y_test, scores, ref_scores)
    out["fit_seconds"] = fit_time
    out["score_seconds"] = score_time
    return out


def _build_rrcf_forest(x_train: np.ndarray, n_trees: int = 20, tree_size: int = 128):
    forest = []
    size = min(tree_size, len(x_train))
    rng = np.random.default_rng(SEED)
    for i in range(n_trees):
        idx = rng.choice(len(x_train), size=size, replace=False)
        subset = x_train[idx].copy()
        # Build incrementally to avoid constructor failures on duplicated rows.
        tree = rrcf.RCTree(random_state=SEED + i)
        for point_id, point in zip(idx, subset):
            try:
                tree.insert_point(point, index=int(point_id))
            except Exception:
                noisy = point + rng.normal(loc=0.0, scale=1e-6, size=point.shape).astype(np.float32)
                tree.insert_point(noisy, index=int(point_id))
        forest.append(tree)
    return forest


def _rrcf_score_batch(forest: list, x: np.ndarray, start_idx: int) -> np.ndarray:
    scores = np.zeros(len(x), dtype=np.float64)
    for i, row in enumerate(x):
        row_id = start_idx + i
        s = 0.0
        for tree in forest:
            tree.insert_point(row, index=row_id)
            s += tree.codisp(row_id)
            tree.forget_point(row_id)
        scores[i] = s / len(forest)
    return scores


def run_rrcf(split: DatasetSplit) -> dict:
    rng = np.random.default_rng(SEED)
    x_train = split.x_train + rng.normal(loc=0.0, scale=1e-8, size=split.x_train.shape).astype(np.float32)
    x_test = split.x_test + rng.normal(loc=0.0, scale=1e-8, size=split.x_test.shape).astype(np.float32)

    t0 = time.perf_counter()
    forest = _build_rrcf_forest(x_train, n_trees=20, tree_size=128)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    ref_scores = _rrcf_score_batch(forest, x_train, start_idx=10_000_000)
    scores = _rrcf_score_batch(forest, x_test, start_idx=20_000_000)
    score_time = time.perf_counter() - t1

    out = _scores_to_metrics(split.y_test, scores, ref_scores)
    out["fit_seconds"] = fit_time
    out["score_seconds"] = score_time
    return out


def _load_kitnet_class():
    repo_root = Path(__file__).resolve().parents[2]
    kitnet_repo = repo_root / "KitNET-py"
    if str(kitnet_repo) not in sys.path:
        sys.path.insert(0, str(kitnet_repo))

    # KitNET-py uses numpy.Inf, which was removed in NumPy 2.x.
    if not hasattr(np, "Inf"):
        np.Inf = np.inf  # type: ignore[attr-defined]

    kit_module = importlib.import_module("KitNET")
    return kit_module.KitNET


def run_kitnet(split: DatasetSplit) -> dict:
    KitNETClass = _load_kitnet_class()

    n_train = len(split.x_train)
    fm_grace = min(1000, max(100, int(0.4 * n_train)))
    if fm_grace >= n_train:
        fm_grace = max(10, n_train // 2)

    model = KitNETClass(
        split.x_train.shape[1],
        max_autoencoder_size=10,
        FM_grace_period=fm_grace,
        AD_grace_period=0,
        learning_rate=0.1,
        hidden_ratio=0.75,
    )

    t0 = time.perf_counter()
    for x in split.x_train:
        model.train(x)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    ref_scores = np.array([float(model.execute(x)) for x in split.x_train], dtype=np.float64)
    scores = np.array([float(model.execute(x)) for x in split.x_test], dtype=np.float64)
    score_time = time.perf_counter() - t1

    out = _scores_to_metrics(split.y_test, scores, ref_scores)
    out["fit_seconds"] = fit_time
    out["score_seconds"] = score_time
    return out


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    splits = [
        load_nbaiot(data_dir),
        load_iot23(data_dir),
        load_ciciot2023(data_dir),
    ]

    runners = {
        "River-HalfSpaceTrees": run_river_hst,
        "PySAD-xStream": run_pysad_xstream,
        "RRCF": run_rrcf,
        "KitNET": run_kitnet,
    }

    rows = []
    for split in splits:
        print(f"\n=== Dataset: {split.name} ===")
        print(
            f"train={len(split.x_train)} "
            f"test={len(split.x_test)} "
            f"(benign={int(np.sum(split.y_test == 0))}, attack={int(np.sum(split.y_test == 1))}) "
            f"features={split.x_train.shape[1]}"
        )
        for model_name, runner in runners.items():
            print(f"Running {model_name} ...")
            metrics = runner(split)
            row = {"dataset": split.name, "model": model_name, **metrics}
            rows.append(row)
            print(
                f"  ROC-AUC={metrics['roc_auc']:.4f} "
                f"AP={metrics['average_precision']:.4f} "
                f"F1@P95={metrics['f1_at_p95_benign']:.4f} "
                f"fit={metrics['fit_seconds']:.2f}s score={metrics['score_seconds']:.2f}s"
            )

    df = pd.DataFrame(rows)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    csv_path = results_dir / f"benchmark_results_{timestamp}.csv"
    json_path = results_dir / f"benchmark_results_{timestamp}.json"

    df.to_csv(csv_path, index=False)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("\n=== Summary ===")
    print(df[["dataset", "model", "roc_auc", "average_precision", "f1_at_p95_benign", "fit_seconds", "score_seconds"]].to_string(index=False))
    print(f"\nSaved:\n- {csv_path}\n- {json_path}")


if __name__ == "__main__":
    main()
