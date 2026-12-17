"""文字の正規化、文分割、圧縮、キャッシュの照合を行う"""
import unicodedata


def encode(text, nlp):
    """Pass the approved scispaCy pipeline with sentence boundaries enabled."""
    import blake3
    import ftfy
    import regex
    import xxhash
    import zstandard

    normalized = unicodedata.normalize("NFC", ftfy.fix_text(text))
    raw = normalized.encode()
    packed = zstandard.ZstdCompressor().compress(raw)
    return dict(sentences=[s.text for s in nlp(normalized).sents],
                letters=len(regex.findall(r"\p{L}", normalized)), unicode=unicodedata.unidata_version,
                cache=xxhash.xxh3_128_hexdigest(raw), checksum=blake3.blake3(packed).hexdigest(),
                packed=packed)
