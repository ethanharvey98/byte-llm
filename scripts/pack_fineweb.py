import argparse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

from data.utf8 import EOS_BYTE, encode_text_with_eos


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack Parquet files into UTF-8 uint8 binaries")
    parser.add_argument("--input", type=Path, required=True, help="Parquet file or directory")
    parser.add_argument("--out-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--prefix", type=str, default="fineweb")
    parser.add_argument("--val-ratio", type=float, default=0.01)
    args = parser.parse_args()

    files = (
        sorted(p for p in args.input.rglob("*.parquet") if p.is_file())
        if args.input.is_dir()
        else [args.input]
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / f"{args.prefix}_train.bin"
    val_path = args.out_dir / f"{args.prefix}_val.bin"

    total_train = 0
    total_val = 0

    with open(train_path, "wb") as f_train, open(val_path, "wb") as f_val:
        for path in files:
            texts = pq.read_table(path, columns=["text"])["text"].to_pylist()
            chunks = [encode_text_with_eos(t, EOS_BYTE) for t in texts if t]
            if not chunks:
                continue
            data = np.concatenate(chunks)
            split = int(len(data) * (1.0 - args.val_ratio))
            f_train.write(data[:split].tobytes())
            f_val.write(data[split:].tobytes())
            total_train += split
            total_val += len(data) - split

    print(f"Wrote {total_train:,} bytes -> {train_path} and {total_val:,} bytes -> {val_path}")


if __name__ == "__main__":
    main()