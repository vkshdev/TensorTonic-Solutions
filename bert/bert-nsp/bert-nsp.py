def create_nsp_pairs(documents: list, pair_specs: list) -> list:
    """
    Returns sentence_a, sentence_b, and is_next dictionaries in a list.
    """
    results = []
    for spec in pair_specs:
        sentence_a = documents[spec["doc_a"]][spec["sent_a"]]
        sentence_b = documents[spec["doc_b"]][spec["sent_b"]]
        is_next = int(spec["doc_a"] == spec["doc_b"]
            and spec["sent_b"] == spec["sent_a"] + 1)
        results.append({"sentence_a": sentence_a,
            "sentence_b": sentence_b,
            "is_next": is_next})
    return results