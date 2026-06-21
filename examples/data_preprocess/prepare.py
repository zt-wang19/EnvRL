import argparse
import os

import pandas as pd


def _build_rows(size: int, split: str):
    rows = []
    for idx in range(size):
        rows.append(
            {
                "data_source": "text",
                "prompt": [{"role": "user", "content": ""}],
                "ability": "agent",
                "extra_info": {
                    "split": split,
                    "index": idx,
                },
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="text", choices=["text"])
    parser.add_argument("--local_dir", default="data/spid")
    parser.add_argument("--train_data_size", default=256, type=int)
    parser.add_argument("--val_data_size", default=256, type=int)
    args = parser.parse_args()

    output_dir = os.path.join(args.local_dir, args.mode)
    os.makedirs(output_dir, exist_ok=True)

    pd.DataFrame(_build_rows(args.train_data_size, "train")).to_parquet(
        os.path.join(output_dir, "train.parquet")
    )
    pd.DataFrame(_build_rows(args.val_data_size, "test")).to_parquet(
        os.path.join(output_dir, "test.parquet")
    )


if __name__ == "__main__":
    main()
