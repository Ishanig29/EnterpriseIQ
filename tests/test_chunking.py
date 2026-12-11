from backend.core import chunk_text

def test_chunk_text_returns_content():
    text = "A " * 1500
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)

def test_chunk_text_empty():
    assert chunk_text("   ") == []

def test_overlap_must_be_smaller_than_chunk_size():
    try:
        chunk_text("some text", chunk_size=10, overlap=10)
    except ValueError:
        assert True
    else:
        assert False
