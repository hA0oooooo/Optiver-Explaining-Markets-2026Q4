from experiments.text.embedding_research import token_chunks


def test_every_document_token_is_retained_in_order_without_overlap():
    ids=list(range(777))
    chunks=token_chunks(ids)
    assert [token for chunk in chunks for token in chunk]==ids
    assert all(len(chunk)<=254 for chunk in chunks)
    assert len(chunks[-1])==15


def test_empty_facts_have_a_single_empty_chunk_for_neutral_fallback():
    assert token_chunks([])==[[]]
