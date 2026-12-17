"""PubMed XML を順に読み、更新と削除を PMID ごとに反映する"""
def updates(paths, apply):
    """Supply baseline then updates in release order, and a transactional upsert/delete callback."""
    from lxml import etree

    for path in paths:
        for _, node in etree.iterparse(str(path), events=("end",), tag=("PubmedArticle", "DeleteCitation"),
                                       load_dtd=False, no_network=True, resolve_entities=False):
            if node.tag == "DeleteCitation":
                for pmid in node.findall("PMID"):
                    apply(pmid.text, None)
            else:
                key = node.findtext("MedlineCitation/PMID")
                if not key:
                    raise ValueError("missing PMID")
                apply(key, etree.tostring(node))
            node.clear()
            parent = node.getparent()
            if parent is not None:
                while node.getprevious() is not None:
                    del parent[0]
