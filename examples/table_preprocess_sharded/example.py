"""Slurm array で Parquet を分割処理し、ID を照合して DuckDB で集計する"""
from lib.research_runtime import current_shard, shard_plan, verify_shards


def write_part(source, ids, count, folder, batch_size, transform):
    """Use a fresh directory per immutable input. Preserve id and group_id."""
    import pyarrow.parquet as pq

    if not 1 <= count <= len(ids):
        raise ValueError("each shard must contain rows")
    part = current_shard(shard_plan(ids, count))
    source_file = pq.ParquetFile(source)
    if source_file.metadata.num_rows != len(ids):
        raise ValueError("input row count mismatch")
    offset = 0
    groups = []
    for i in range(source_file.num_row_groups):
        rows = source_file.metadata.row_group(i).num_rows
        if offset + rows <= part["start"]:
            offset += rows
        else:
            groups.append(i)
    stream = None
    writer = None
    try:
        for batch in source_file.iter_batches(batch_size=batch_size, row_groups=groups):
            start = max(offset, part["start"])
            stop = min(offset + len(batch), part["stop"])
            if start < stop:
                table = transform(batch.slice(start - offset, stop - start))
                if table.column("id").to_pylist() != ids[start:stop]:
                    raise ValueError("changed IDs")
                if writer is None:
                    stream = (folder / f'{part["index"]}.parquet').open("xb")
                    writer = pq.ParquetWriter(stream, table.schema)
                writer.write_table(table)
            offset += len(batch)
            if offset >= part["stop"]:
                break
    finally:
        if writer is not None:
            writer.close()
        if stream is not None:
            stream.close()


def aggregate(ids, count, folder, scratch):
    import duckdb
    import pyarrow.parquet as pq

    paths = {int(p.stem): p for p in folder.glob("*.parquet") if p.stem.isdecimal()}
    if any(p.stem != str(int(p.stem)) for p in folder.glob("*.parquet")):
        raise ValueError("unexpected shard name")
    observed = {i: pq.read_table(p, columns=["id"]).column("id").to_pylist() for i, p in paths.items()}
    check = verify_shards(shard_plan(ids, count), observed)
    if not check["complete"]:
        raise ValueError(check)
    with duckdb.connect(config={"temp_directory": str(scratch)}) as db:
        return db.execute("SELECT group_id, count(*) FROM read_parquet(?) GROUP BY group_id",
                          [[str(p) for p in paths.values()]]).fetchall()
