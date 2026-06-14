"""
Extract audio features from WAV files using librosa, LAION-CLAP, or both, and
save them to JSON in a clustering-ready format.

The analysis method is selectable:
  - librosa : hand-crafted, duration-normalized features (31-dim vector)
  - clap    : LAION-CLAP learned embeddings (512-dim, L2-normalized)
  - both    : both of the above, stored in separate fields

All files are assumed to be 48 kHz, which matches CLAP's expected input rate.
"""

import argparse
import json
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_RATE = 48000
ANALYSIS_SAMPLES = int(SAMPLE_RATE * 0.5)
DURATION_MIN = 0.5
DURATION_MAX = 4.0
NYQUIST = SAMPLE_RATE / 2
N_MFCC = 13
CLAP_BATCH_SIZE = 16

# Amplitude below which a file is treated as empty/silent and skipped
SILENCE_THRESHOLD = 1e-6

LIBROSA_FEATURE_NAMES = (
    ["duration_norm"]
    + ["rms_mean", "rms_std", "rms_max", "attack_ratio", "tail_ratio"]
    + [
        "spectral_centroid_norm",
        "spectral_bandwidth_norm",
        "spectral_rolloff_norm",
        "spectral_flatness",
        "zero_crossing_rate",
    ]
    + ["harmonic_ratio", "percussive_ratio"]
    + [f"mfcc{i}_mean" for i in range(N_MFCC)]
    + [f"mfcc{i}_std" for i in range(N_MFCC)]
    + ["voiced_ratio"]
)


# ─────────────────────────────────────────────────────────────────────────────
# librosa feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_librosa_vector(file_path: Path) -> tuple[list[float] | None, dict]:
    """
    Extract a flat, normalized librosa feature vector from one audio file.

    Timbre features are computed over a fixed 0.5-second window from the loudest
    segment, so total file length does not bias them. Duration is kept as one
    explicit, normalized feature.

    Returns
    -------
    (vector, meta)
        vector matches LIBROSA_FEATURE_NAMES, or None on silent/empty input.
        meta carries file metadata and an "error" key when skipped.
    """
    y, sr = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)

    meta = {"file": file_path.name, "duration_sec": round(float(duration), 4)}

    if y.size == 0 or np.max(np.abs(y)) < SILENCE_THRESHOLD:
        meta["error"] = "empty_or_silent"
        return None, meta

    feats: list[float] = []

    # Duration as an explicit normalized feature (0.5s -> 0.0, 4.0s -> 1.0)
    feats.append(
        float(np.clip((duration - DURATION_MIN) / (DURATION_MAX - DURATION_MIN), 0.0, 1.0))
    )

    # Fixed-length window from the loudest 0.5-second segment
    if len(y) <= ANALYSIS_SAMPLES:
        y_win = np.pad(y, (0, ANALYSIS_SAMPLES - len(y)))  # short files: zero-pad
    else:
        rms_full = librosa.feature.rms(y=y, frame_length=512, hop_length=128)[0]
        peak_sample = int(np.argmax(rms_full)) * 128
        start = max(0, min(peak_sample, len(y) - ANALYSIS_SAMPLES))
        y_win = y[start: start + ANALYSIS_SAMPLES]

    # Envelope features
    rms = librosa.feature.rms(y=y_win, frame_length=512, hop_length=128)[0]
    peak_time_w = int(np.argmax(rms)) * 128 / sr
    window_sec = ANALYSIS_SAMPLES / sr
    attack_ratio = peak_time_w / (window_sec + 1e-9)
    tail_start = int(len(rms) * 0.8)
    tail_energy = float(rms[tail_start:].mean()) if tail_start < len(rms) else 0.0
    tail_ratio = tail_energy / (float(rms.max()) + 1e-9)

    feats += [
        float(rms.mean()), float(rms.std()), float(rms.max()),
        float(attack_ratio), float(tail_ratio),
    ]

    # Spectral features (normalized by Nyquist where applicable)
    centroid = librosa.feature.spectral_centroid(y=y_win, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y_win, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y_win, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(y=y_win)[0]
    zcr = librosa.feature.zero_crossing_rate(y_win)[0]

    feats += [
        float(centroid.mean()) / NYQUIST,
        float(bandwidth.mean()) / NYQUIST,
        float(rolloff.mean()) / NYQUIST,
        float(flatness.mean()),
        float(zcr.mean()),
    ]

    # Harmonic / percussive ratio
    try:
        harmonic, percussive = librosa.effects.hpss(y_win)
        total = float(np.abs(y_win).mean()) + 1e-9
        feats += [
            float(np.abs(harmonic).mean()) / total,
            float(np.abs(percussive).mean()) / total,
        ]
    except Exception:
        feats += [0.5, 0.5]

    # MFCCs (normalized): 13 means then 13 stds
    mfccs = librosa.feature.mfcc(y=y_win, sr=sr, n_mfcc=N_MFCC)
    feats += list((mfccs.mean(axis=1) / 100.0).astype(float))
    feats += list((mfccs.std(axis=1) / 50.0).astype(float))

    # Voiced ratio
    try:
        _, voiced_flag, _ = librosa.pyin(
            y_win, fmin=librosa.note_to_hz("C3"), fmax=librosa.note_to_hz("C7"),
            sr=sr, frame_length=1024,
        )
        feats.append(float(np.sum(voiced_flag) / (len(voiced_flag) + 1e-9)))
    except Exception:
        feats.append(0.0)

    if len(feats) != len(LIBROSA_FEATURE_NAMES):
        raise ValueError(
            f"Feature length mismatch: got {len(feats)}, "
            f"expected {len(LIBROSA_FEATURE_NAMES)}"
        )

    vector = [round(float(v) if np.isfinite(v) else 0.0, 6) for v in feats]
    return vector, meta


def check_file(file_path: Path) -> dict:
    """
    Lightweight validity check used when librosa features are NOT computed
    (i.e. CLAP-only mode). Loads the file just to gather duration and detect
    silence, mirroring the skip behavior of extract_librosa_vector().

    Returns metadata with an "error" key set when the file should be skipped.
    """
    y, sr = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)
    meta = {"file": file_path.name, "duration_sec": round(float(duration), 4)}
    if y.size == 0 or np.max(np.abs(y)) < SILENCE_THRESHOLD:
        meta["error"] = "empty_or_silent"
    return meta


# ─────────────────────────────────────────────────────────────────────────────
# CLAP embedding extraction
# ─────────────────────────────────────────────────────────────────────────────

def load_clap_model():
    """
    Lazily import and load the LAION-CLAP model, with quiet output.

    Suppresses the very verbose per-parameter checkpoint log, the transformers
    "LOAD REPORT" table, and assorted UserWarnings, so the console stays clean
    when processing many files. Also works around the position_ids state_dict
    mismatch seen with newer transformers versions.

    Returns the loaded model, or None if it cannot be loaded.
    """
    import warnings

    try:
        import laion_clap
    except Exception as e:
        print(f"⚠️  Could not import laion_clap: {type(e).__name__}: {e}")
        print("    If this says \"No module named 'torch'\", run: pip install torch")
        return None

    # Silence the transformers load-report table and noisy warnings
    try:
        from transformers import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass
    warnings.filterwarnings("ignore", category=UserWarning)

    print("Loading CLAP model (downloading checkpoint on first run)...")
    model = laion_clap.CLAP_Module(enable_fusion=False)

    # Work around the position_ids mismatch with newer transformers/torch.
    original_load = model.model.load_state_dict

    def lenient_load(state_dict, strict=True):
        return original_load(state_dict, strict=False)

    model.model.load_state_dict = lenient_load
    try:
        # verbose=False suppresses the long per-parameter "Loaded" listing
        model.load_ckpt(verbose=False)
    finally:
        model.model.load_state_dict = original_load

    return model


def compute_clap_embeddings(model, file_paths: list[Path]) -> dict[str, list[float]]:
    """Compute CLAP embeddings in batches with a tqdm progress bar."""
    embeddings: dict[str, list[float]] = {}
    if model is None or not file_paths:
        return embeddings

    total = len(file_paths)
    # One bar that advances by the number of files in each processed batch
    with tqdm(total=total, desc="CLAP", unit="file") as bar:
        for i in range(0, total, CLAP_BATCH_SIZE):
            batch = file_paths[i: i + CLAP_BATCH_SIZE]
            try:
                embeds = model.get_audio_embedding_from_filelist(
                    x=[str(p) for p in batch], use_tensor=False
                )
            except Exception as e:
                print(f"  -> CLAP batch failed ({batch[0].name} ...): {e}")
                bar.update(len(batch))
                continue
            for p, emb in zip(batch, embeds):
                embeddings[p.name] = [round(float(v), 6) for v in np.asarray(emb).flatten()]
            bar.update(len(batch))

    return embeddings


# ─────────────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────────────

def analyze_folder(folder: Path, method: str, recursive: bool = False) -> dict:
    """
    Analyze every WAV file in `folder` using the selected method.

    Parameters
    ----------
    method : str
        One of "librosa", "clap", or "both".

    Returns a clustering-ready dict. Only the fields relevant to the selected
    method are populated.
    """
    use_librosa = method in ("librosa", "both")
    use_clap = method in ("clap", "both")

    pattern = "**/*.wav" if recursive else "*.wav"
    files = sorted({p for p in folder.glob(pattern)} |
                   {p for p in folder.glob(pattern.upper())})

    # Step 1: per-file validity + (optional) librosa features
    valid: list[dict] = []
    skipped: list[dict] = []
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}")
        try:
            if use_librosa:
                vector, meta = extract_librosa_vector(f)
            else:
                meta, vector = check_file(f), None
        except Exception as e:
            print(f"  -> failed: {e}")
            skipped.append({"file": f.name, "error": str(e)})
            continue

        if meta.get("error"):
            print(f"  -> skipped: {meta['error']}")
            skipped.append(meta)
            continue

        item = {**meta, "path": f}
        if use_librosa:
            item["librosa_vector"] = vector
        valid.append(item)

    # Step 2: CLAP embeddings (batched) for the files that passed step 1
    clap_dim = None
    clap_model_name = None
    if use_clap and valid:
        model = load_clap_model()
        if model is not None:
            clap_model_name = "laion_clap_default_630k"
            clap_map = compute_clap_embeddings(model, [it["path"] for it in valid])
            for it in valid:
                emb = clap_map.get(it["file"])
                it["clap_embedding"] = emb
                if emb is not None and clap_dim is None:
                    clap_dim = len(emb)

    # Drop internal-only "path" key before serialization
    items = [{k: v for k, v in it.items() if k != "path"} for it in valid]

    # Assemble output, including only the blocks relevant to the chosen method
    result: dict = {
        "method": method,
        "sample_rate": SAMPLE_RATE,
        "count": len(items),
    }
    if use_librosa:
        result["librosa"] = {
            "feature_names": LIBROSA_FEATURE_NAMES,
            "n_features": len(LIBROSA_FEATURE_NAMES),
        }
    if use_clap:
        result["clap"] = {
            "model": clap_model_name,
            "dim": clap_dim,
            "l2_normalized": True,  # CLAP outputs are L2-normalized
        }
    result["items"] = items
    result["skipped"] = skipped
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract librosa and/or CLAP features to JSON for clustering (48 kHz)."
    )
    parser.add_argument("folder", type=Path, help="Folder containing WAV files")
    parser.add_argument("-o", "--output", type=Path, default=Path("features.json"),
                        help="Output JSON path (default: features.json)")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="Search subfolders recursively")
    parser.add_argument("-m", "--method", choices=["librosa", "clap", "both"],
                        default="both",
                        help="Feature extraction method (default: both)")
    args = parser.parse_args()

    if not args.folder.is_dir():
        raise SystemExit(f"Not a directory: {args.folder}")

    data = analyze_folder(args.folder, method=args.method, recursive=args.recursive)

    with args.output.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)

    print(f"\nSaved {data['count']} items to {args.output} (method: {data['method']})")
    if "librosa" in data:
        print(f"  librosa: {data['librosa']['n_features']} features")
    if "clap" in data:
        dim = data["clap"]["dim"]
        print(f"  clap:    {dim} dims ({'enabled' if dim else 'unavailable'})")
    if data["skipped"]:
        print(f"  skipped: {len(data['skipped'])} file(s)")


if __name__ == "__main__":
    main()