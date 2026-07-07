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

import shutil
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import umap
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler

def copy_into_cluster_folders(files: list[str], labels: np.ndarray,
                              wav_dir: Path, dest_dir: Path,
                              recursive: bool = False) -> None:
    """
    Copy each WAV file into a per-cluster subfolder under dest_dir.

    Folders are named "cluster_000", "cluster_001", ... Source files are located
    by name inside wav_dir (optionally searched recursively). Files that cannot
    be found are reported and skipped. Existing copies are overwritten.
    """
    # Map filename -> full source path (first match wins)
    pattern = "**/*" if recursive else "*"
    source_map: dict[str, Path] = {}
    for p in wav_dir.glob(pattern):
        if p.is_file() and p.name not in source_map:
            source_map[p.name] = p

    dest_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing = 0
    for fname, label in zip(files, labels):
        src = source_map.get(fname)
        if src is None:
            print(f"  ⚠️  source not found, skipped: {fname}")
            missing += 1
            continue
        cluster_folder = dest_dir / f"cluster_{int(label):03d}"
        cluster_folder.mkdir(exist_ok=True)
        shutil.copy2(src, cluster_folder / fname)
        copied += 1

    print(f"Copied {copied} files into {dest_dir} "
          f"({len(set(labels.tolist()))} cluster folders)"
          + (f", {missing} missing" if missing else ""))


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


def assign_cluster_colors(embedding_2d: np.ndarray, labels: np.ndarray) -> dict:
    """
    Color clusters so that spatially adjacent clusters receive different colors,
    making boundaries easy to distinguish (a map-coloring approach).

    Adjacency between clusters is derived from a Delaunay triangulation of their
    centroids. A greedy graph coloring (high-degree nodes first) then assigns a
    color index to each cluster such that no two neighbors share one. Indices are
    mapped to evenly spaced, saturated hues for maximum visual separation.

    Returns a dict mapping cluster label -> RGB tuple.
    """
    import colorsys
    from scipy.spatial import Delaunay

    unique = np.unique(labels)
    centroids = np.array([embedding_2d[labels == u].mean(axis=0) for u in unique])
    idx_of = {u: i for i, u in enumerate(unique)}

    # Build cluster adjacency from a Delaunay triangulation of the centroids
    adjacency = {i: set() for i in range(len(unique))}
    if len(unique) >= 4:
        for simplex in Delaunay(centroids).simplices:
            for a in simplex:
                for b in simplex:
                    if a != b:
                        adjacency[a].add(b)

    # Greedy coloring: process the most-connected clusters first
    order = sorted(range(len(unique)), key=lambda i: len(adjacency[i]), reverse=True)
    color_idx = {}
    for node in order:
        used = {color_idx[nb] for nb in adjacency[node] if nb in color_idx}
        c = 0
        while c in used:
            c += 1
        color_idx[node] = c

    # Map each color index to an evenly spaced, saturated hue
    n_colors = max(color_idx.values()) + 1
    palette = [colorsys.hsv_to_rgb(h / n_colors, 0.75, 0.95) for h in range(n_colors)]

    return {u: palette[color_idx[idx_of[u]]] for u in unique}
    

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
    parser.add_argument("--copy-to", type=Path, default=None,
                        help="Copy WAV files into per-cluster subfolders here")
    parser.add_argument("--wav-dir", type=Path, default=None,
                        help="Folder containing the source WAV files "
                             "(required with --copy-to)")
    parser.add_argument("--copy-recursive", action="store_true",
                        help="Search --wav-dir recursively for source files")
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

        bg_color = "#15171c"

        fig, ax = plt.subplots(figsize=(16, 9))
        fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(bg_color)

        # Adjacent clusters get distinct colors so boundaries stand out
        color_map = assign_cluster_colors(embedding_2d, labels)
        point_colors = [color_map[label] for label in labels]

        ax.scatter(embedding_2d[:, 0], embedding_2d[:, 1],
                   c=point_colors, s=3, alpha=0.5)

        # Cluster numbers at centroids, in semi-transparent white
        for label in np.unique(labels):
            mask = labels == label
            cx = embedding_2d[mask, 0].mean()
            cy = embedding_2d[mask, 1].mean()
            ax.text(cx, cy, str(int(label)),
                    fontsize=6, weight="bold",
                    color="white", alpha=0.6,
                    ha="center", va="center")

        ax.axis("off")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=400, facecolor=fig.get_facecolor())
        print(f"Saved plot to {args.plot}")
        
    # ── Optional: copy WAVs into per-cluster folders ──────────────────────────
    if args.copy_to is not None:
        if args.wav_dir is None:
            raise SystemExit("--copy-to requires --wav-dir (where the WAV files are).")
        if not args.wav_dir.is_dir():
            raise SystemExit(f"--wav-dir not found: {args.wav_dir}")
        print(f"\nCopying WAV files into per-cluster folders under {args.copy_to}...")
        copy_into_cluster_folders(
            files, labels, args.wav_dir, args.copy_to,
            recursive=args.copy_recursive,
        )


if __name__ == "__main__":
    main()