"""
Cluster the audio features produced by analyze.py using UMAP + HDBSCAN.

Workflow:
  1. Load features.json and build a feature matrix from the chosen source
     (CLAP embeddings, librosa vectors, or both).
  2. Standardize features, then reduce to 2D with UMAP.
  3. Cluster on the 2D embedding with HDBSCAN (min_samples=1 yields many
     fine-grained clusters), then reassign noise points to the nearest cluster.
  4. Save cluster assignments (+ 2D coords) to JSON and optionally a scatter plot.

Run analyze.py first to generate features.json.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import umap
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler


def build_matrix(data: dict, source: str) -> tuple[np.ndarray, list[str]]:
    """
    Build a raw (unscaled) feature matrix from the loaded JSON.

    Parameters
    ----------
    source : str
        "clap", "librosa", or "both".

    Returns
    -------
    (X, files)
        X     : (n_samples, n_features) float32 matrix, unscaled
        files : list of filenames aligned with X rows
    """
    items = data["items"]
    use_clap = source in ("clap", "both")
    use_librosa = source in ("librosa", "both")

    # Keep only items that have every required field populated
    usable = []
    for it in items:
        if use_clap and it.get("clap_embedding") is None:
            continue
        if use_librosa and it.get("librosa_vector") is None:
            continue
        usable.append(it)

    if not usable:
        raise SystemExit(f"No items with the required features for source='{source}'.")

    files = [it["file"] for it in usable]
    blocks = []
    if use_librosa:
        blocks.append(np.array([it["librosa_vector"] for it in usable], dtype=np.float32))
    if use_clap:
        blocks.append(np.array([it["clap_embedding"] for it in usable], dtype=np.float32))

    X = np.hstack(blocks).astype(np.float32)
    return X, files


def cluster(feature_matrix: np.ndarray, n_neighbors: int, min_cluster_size: int,
            min_samples: int, cluster_selection_method: str,
            cluster_selection_epsilon: float, seed: int
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standardize features -> UMAP (2D) -> HDBSCAN clustering.

    Noise points (label == -1) are reassigned to their nearest non-noise
    cluster, so the returned labels contain no noise.

    Returns
    -------
    (embedding_2d, labels, probabilities)
        probabilities are HDBSCAN's membership strengths; reassigned (formerly
        noise) points keep a probability of 0.0.
    """
    X = StandardScaler().fit_transform(feature_matrix)

    embedding_2d = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.1,
        metric="euclidean",
        random_state=seed,
    ).fit_transform(X)

    clusterer = HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
        cluster_selection_method=cluster_selection_method,
        cluster_selection_epsilon=cluster_selection_epsilon,
        copy=True,  # silences the FutureWarning about the copy default
    )
    labels = clusterer.fit_predict(embedding_2d)
    probs = getattr(clusterer, "probabilities_", np.ones(len(labels))).copy()

    # Reassign noise points (label == -1) to the nearest non-noise cluster
    noise_idx = np.where(labels == -1)[0]
    nonnoise_idx = np.where(labels != -1)[0]
    if len(noise_idx) > 0 and len(nonnoise_idx) > 0:
        for ni in noise_idx:
            dists = np.linalg.norm(embedding_2d[nonnoise_idx] - embedding_2d[ni], axis=1)
            labels[ni] = labels[nonnoise_idx[np.argmin(dists)]]

    return embedding_2d, labels, probs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cluster audio features with UMAP + HDBSCAN."
    )
    parser.add_argument("-i", "--input", type=Path, default=Path("features.json"),
                        help="Input JSON from analyze.py (default: features.json)")
    parser.add_argument("-o", "--output", type=Path, default=Path("clusters.json"),
                        help="Output JSON with cluster assignments (default: clusters.json)")
    parser.add_argument("-s", "--source", choices=["clap", "librosa", "both"],
                        default="clap",
                        help="Which features to cluster on (default: clap)")
    parser.add_argument("--n-neighbors", type=int, default=15,
                        help="UMAP n_neighbors (default: 15)")
    parser.add_argument("--min-cluster-size", type=int, default=15,
                        help="HDBSCAN minimum cluster size (default: 15)")
    parser.add_argument("--min-samples", type=int, default=1,
                        help="HDBSCAN min_samples (default: 1, for fine clusters)")
    parser.add_argument("--cluster-selection-method", choices=["eom", "leaf"],
                        default="eom",
                        help="HDBSCAN cluster selection method (default: eom)")
    parser.add_argument("--cluster-selection-epsilon", type=float, default=0.0,
                        help="Merge clusters closer than this distance (default: 0.0)")
    parser.add_argument("--plot", type=Path, default=None,
                        help="Optional path to save a 2D scatter plot (e.g. clusters.png)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"Input not found: {args.input}")

    with args.input.open(encoding="utf-8") as f:
        data = json.load(f)

    X, files = build_matrix(data, args.source)
    print(f"Loaded {len(files)} samples, {X.shape[1]} features (source={args.source})")

    print("Standardizing -> UMAP (2D) -> HDBSCAN...")
    embedding_2d, labels, probs = cluster(
        X,
        n_neighbors=args.n_neighbors,
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        cluster_selection_method=args.cluster_selection_method,
        cluster_selection_epsilon=args.cluster_selection_epsilon,
        seed=args.seed,
    )

    # ── Summary (noise has been reassigned, so labels are all >= 0) ───────────
    counts = Counter(labels.tolist())
    n_clusters = len(counts)
    sizes = sorted(counts.values(), reverse=True)
    print(f"\nFound {n_clusters} clusters")
    print(f"  largest: {sizes[0]} files, smallest: {sizes[-1]} files, "
          f"median: {int(np.median(sizes))} files")

    # ── Build and save the mapping ────────────────────────────────────────────
    results = [
        {
            "file": fname,
            "cluster": int(label),
            "probability": round(float(prob), 4),
            "x": round(float(xy[0]), 4),
            "y": round(float(xy[1]), 4),
        }
        for fname, label, prob, xy in zip(files, labels, probs, embedding_2d)
    ]

    with args.output.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "source": args.source,
                "n_samples": len(files),
                "n_clusters": n_clusters,
                "params": {
                    "n_neighbors": args.n_neighbors,
                    "min_cluster_size": args.min_cluster_size,
                    "min_samples": args.min_samples,
                    "cluster_selection_method": args.cluster_selection_method,
                },
                "items": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nSaved cluster assignments to {args.output}")

    # ── Optional 2D scatter plot ──────────────────────────────────────────────
    if args.plot is not None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plot. (pip install matplotlib)")
            return

        fig, ax = plt.subplots(figsize=(12, 10))
        sc = ax.scatter(embedding_2d[:, 0], embedding_2d[:, 1],
                        c=labels, cmap="tab20", s=6)
        ax.set_title(f"UMAP + HDBSCAN ({n_clusters} clusters, source={args.source})")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        fig.colorbar(sc, ax=ax, label="cluster")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"Saved plot to {args.plot}")


if __name__ == "__main__":
    main()