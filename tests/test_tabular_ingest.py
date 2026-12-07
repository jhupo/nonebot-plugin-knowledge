import io

from knowledge.ingest import parse_document_blocks


def test_parse_csv_and_tsv_blocks() -> None:
    csv_bytes = "Dept,Owner,Limit\nOps,Alice,500\nFinance,Bob,1000\n".encode("utf-8-sig")
    blocks = parse_document_blocks(csv_bytes, ext="csv", title="policy.csv")
    assert len(blocks) == 1
    assert blocks[0].section_path == "policy.csv"
    assert "| Dept | Owner | Limit |" in blocks[0].text
    assert "| Ops | Alice | 500 |" in blocks[0].text

    tsv_bytes = b"Key\tValue\nSLA\t99.9%\n"
    tsv_blocks = parse_document_blocks(tsv_bytes, ext="tsv", title="sla.tsv")
    assert "| SLA | 99.9% |" in tsv_blocks[0].text


def test_parse_xlsx_expands_merged_cells_by_sheet() -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Pricing"
    ws.append(["Tier", "Region", "Price"])
    ws.append(["Pro", "CN", 99])
    ws.append([None, "US", 129])
    ws.merge_cells("A2:A3")

    buf = io.BytesIO()
    wb.save(buf)
    wb.close()

    blocks = parse_document_blocks(buf.getvalue(), ext="xlsx", title="pricing.xlsx")
    assert len(blocks) == 1
    assert blocks[0].section_path == "Pricing"
    assert "| Pro | CN | 99 |" in blocks[0].text
    assert "| Pro | US | 129 |" in blocks[0].text
