import io

import pytest
from docx import Document as DocxDocument

from backend.loaders import UnsupportedFormatError, get_loader, load_documents


def _minimal_pdf(text: str) -> bytes:
    """Hand-built one-page PDF with a text object (no extra dependencies)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for i, body in enumerate(objs, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode())
    return out.getvalue()


def test_txt_and_md_loaders_preserve_filename():
    docs = load_documents("notes.md", b"# Title\nSome markdown text")
    assert docs[0].metadata == {"source": "notes.md", "file_type": "md"}
    assert "markdown" in docs[0].page_content


def test_docx_loader_reads_paragraphs_and_tables():
    d = DocxDocument()
    d.add_paragraph("Remote work is allowed two days per week.")
    table = d.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Grade"
    table.cell(0, 1).text = "Allowance"
    buf = io.BytesIO()
    d.save(buf)
    docs = load_documents("hr.docx", buf.getvalue())
    assert "two days per week" in docs[0].page_content
    assert "Grade | Allowance" in docs[0].page_content
    assert docs[0].metadata["file_type"] == "docx"


def test_pdf_loader_records_page_numbers():
    docs = load_documents("handbook.pdf", _minimal_pdf("Overtime requires prior approval"))
    assert len(docs) == 1
    assert docs[0].metadata["page"] == 1
    assert "Overtime" in docs[0].page_content


def test_unsupported_format_rejected():
    with pytest.raises(UnsupportedFormatError):
        get_loader("malware.exe", b"MZ")
