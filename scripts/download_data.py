#!/usr/bin/env python3
"""Get the UNSW-NB15 training/testing partition CSVs into data/.

Two sources:
  python scripts/download_data.py                       # download from Kaggle
  python scripts/download_data.py --from PATH/TO/FOLDER  # copy from the official UNSW download
"""

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

TRAIN_NAME = "UNSW_NB15_training-set.csv"
TEST_NAME = "UNSW_NB15_testing-set.csv"
EXPECTED_ROWS = {TRAIN_NAME: 175_341, TEST_NAME: 82_332}

KAGGLE_HANDLE = "mrwellsdavid/unsw-nb15"

REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_DIR / "data"


def find_file(root: Path, name: str) -> Path:
    matches = sorted(root.rglob(name))
    if not matches:
        sys.exit(f"Could not find {name} under {root}")
    if len(matches) > 1:
        print(f"Note: found {len(matches)} copies of {name}, using {matches[0]}")
    return matches[0]


def from_kaggle() -> dict:
    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed. Run: pip install kagglehub")
    print(f"Downloading {KAGGLE_HANDLE} from Kaggle (cached after the first time)...")
    try:
        root = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    except Exception as e:
        sys.exit(
            f"Kaggle download failed: {e}\n"
            "If it's an authentication error, put your Kaggle API token in ~/.kaggle/kaggle.json\n"
            "(Kaggle > Settings > API > Create New Token), or set KAGGLE_USERNAME and KAGGLE_KEY.\n"
            "Or download the CSVs by hand and use --from."
        )
    return {TRAIN_NAME: find_file(root, TRAIN_NAME), TEST_NAME: find_file(root, TEST_NAME)}


def from_folder(folder: Path) -> dict:
    folder = folder.expanduser().resolve()
    if not folder.is_dir():
        sys.exit(f"Not a folder: {folder}")
    return {TRAIN_NAME: find_file(folder, TRAIN_NAME), TEST_NAME: find_file(folder, TEST_NAME)}


def summarize(path: Path) -> int:
    df = pd.read_csv(path, low_memory=False)
    for col in ("label", "attack_cat"):
        if col not in df.columns:
            sys.exit(f"{path.name} has no '{col}' column. Is this the right file?")
    counts = df["label"].value_counts().sort_index()
    print(f"  {path.name}: {len(df):,} rows, {df.shape[1]} columns, "
          f"normal={counts.get(0, 0):,}, attack={counts.get(1, 0):,}")
    return len(df)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="src", type=Path,
                        help="folder with the official UNSW download (searched recursively)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output folder (default: {DEFAULT_OUT})")
    parser.add_argument("--force", action="store_true", help="overwrite existing files in the output folder")
    args = parser.parse_args()

    out = args.out.expanduser().resolve()
    existing = [n for n in EXPECTED_ROWS if (out / n).exists()]
    if existing and not args.force:
        print(f"Already present in {out}: {existing}. Use --force to replace. Checking them:")
        for n in existing:
            summarize(out / n)
        return

    sources = from_folder(args.src) if args.src else from_kaggle()

    print("Checking source files:")
    rows = {name: summarize(path) for name, path in sources.items()}

    if rows[TRAIN_NAME] == EXPECTED_ROWS[TEST_NAME] and rows[TEST_NAME] == EXPECTED_ROWS[TRAIN_NAME]:
        print("\nWARNING: the training and testing files are swapped in this copy "
              "(training has the test-set row count). Swapping them back so that\n"
              f"{TRAIN_NAME} has {EXPECTED_ROWS[TRAIN_NAME]:,} rows, matching the official description.")
        sources = {TRAIN_NAME: sources[TEST_NAME], TEST_NAME: sources[TRAIN_NAME]}
    elif rows != EXPECTED_ROWS:
        print(f"\nWARNING: row counts {rows} don't match the official sizes {EXPECTED_ROWS}. "
              "Copying anyway, but check that this is the right version of the dataset.")

    out.mkdir(parents=True, exist_ok=True)
    for name, src in sources.items():
        shutil.copy2(src, out / name)

    print(f"\nWrote to {out}:")
    for name in EXPECTED_ROWS:
        summarize(out / name)
    print("\nFor Colab: upload these two files to the shared Drive folder ECS271-Project/data/.")


if __name__ == "__main__":
    main()
