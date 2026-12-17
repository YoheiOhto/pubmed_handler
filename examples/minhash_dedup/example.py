"""同じ Slurm array 分担内で MinHash による重複候補を探す"""
def execute(stages, workers, folder):
    """Supply datatrove reader and MinhashDedupSignature stages. Merge across shards separately."""
    from datatrove.executor import LocalPipelineExecutor

    return LocalPipelineExecutor(pipeline=stages, tasks=workers, workers=workers,
                                 logging_dir=str(folder)).run()


def reference(rows, *, threshold, permutations, seed):
    from datasketch import MinHash, MinHashLSH

    index = MinHashLSH(threshold=threshold, num_perm=permutations)
    for key, shingles in rows:
        signature = MinHash(num_perm=permutations, seed=seed)
        signature.update_batch([word.encode() for word in shingles])
        yield key, sorted(index.query(signature))
        index.insert(key, signature)
