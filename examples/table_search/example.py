"""表のスキーマを検査し、埋め込みと文字列の類似度を調べる"""
def search(frame, columns, vectors, query, text, k):
    import faiss
    import pandera.pandas as pa
    from rapidfuzz.fuzz import ratio

    checked = pa.DataFrameSchema(columns, strict=True).validate(frame)
    if len(checked) != len(vectors) or not 1 <= k <= len(checked) or len(query) != 1:
        raise ValueError("unaligned rows or invalid query")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    distances, indices = index.search(query, k)
    return [(int(i), float(d), ratio(text, checked.iloc[i]["text"]))
            for i, d in zip(indices[0], distances[0]) if i >= 0]
