from career_bot.retrieval.knowledge_base import collection_name, split_text


def test_short_text_is_one_chunk():
    assert split_text("Short page.") == ["Short page."]


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} about future skills." for i in range(200))
    chunks = split_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    assert chunks[0][-20:].strip()[:10] in chunks[1]  # overlap carries context forward
    assert chunks[-1].endswith("future skills.")


def test_prefers_sentence_boundary():
    text = "A" * 200 + ". " + "B" * 200
    assert split_text(text, size=300, overlap=20)[0].endswith(".")


def test_empty_text():
    assert split_text("") == []


def test_collection_name_per_embedding_model():
    small = collection_name("wef_reports", "openai/text-embedding-3-small")
    qwen = collection_name("wef_reports", "qwen/qwen3-embedding-8b")
    assert small == "wef_reports-openai-text-embedding-3-small"
    assert small != qwen and len(small) <= 63
