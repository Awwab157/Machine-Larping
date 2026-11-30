"""Write complete validation and test sets (non-weather + weather columns), streaming in chunks
so the full 1.9M-row tables never sit in memory at once.

Output: data/processed/val.parquet, data/processed/test.parquet
Each row gets `known_station` = 1 if the station has training rows (D15).
"""
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "data" / "processed"
BATCH = 200_000


def main() -> None:
    train_st = set(pq.read_table(P / "train_sample.parquet", columns=["StationId"]).column(0).unique().to_pylist())
    full_train = pq.read_table(P / "features_noweather.parquet", columns=["StationId", "split"])
    train_st |= set(pc.filter(full_train.column("StationId"), pc.equal(full_train.column("split"), "train")).unique().to_pylist())
    del full_train

    nw, wx = pq.ParquetFile(P / "features_noweather.parquet"), pq.ParquetFile(P / "features_weather.parquet")
    writers, counts = {}, {"val": 0, "test": 0}
    for b_nw, b_wx in zip(nw.iter_batches(batch_size=BATCH), wx.iter_batches(batch_size=BATCH)):
        assert b_nw.column(b_nw.schema.get_field_index("Datetime")).equals(b_wx.column(b_wx.schema.get_field_index("Datetime")))
        t = pa.Table.from_batches([b_nw])
        for name in b_wx.schema.names[2:]:
            t = t.append_column(name, b_wx.column(b_wx.schema.get_field_index(name)))
        known = pa.array([int(s in train_st) for s in t.column("StationId").to_pylist()], pa.int8())
        t = t.append_column("known_station", known)
        for split in ("val", "test"):
            part = t.filter(pc.equal(t.column("split"), split))
            if part.num_rows:
                if split not in writers:
                    writers[split] = pq.ParquetWriter(P / f"{split}.parquet", part.schema)
                writers[split].write_table(part)
                counts[split] += part.num_rows
    for w in writers.values():
        w.close()
    for split in ("val", "test"):
        t = pq.read_table(P / f"{split}.parquet", columns=["StationId", "known_station"])
        k = pc.sum(t.column("known_station")).as_py()
        print(f"{split}: {counts[split]:,} rows | stations {len(t.column('StationId').unique())} | "
              f"rows from known stations {k:,} ({k / counts[split]:.0%})")


if __name__ == "__main__":
    main()
