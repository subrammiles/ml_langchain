"""Document loaders and text splitters: the first steps of every RAG pipeline.

Loader:   reads a source (file, web page, PDF, database) into Document objects
          (page_content + metadata such as the source and page number).
Splitter: cuts long documents into chunks small enough to embed and to fit
          in the prompt, keeping some overlap so ideas are not cut in half.

Note: the ready-made loaders (TextLoader, CSVLoader, PyPDFLoader, ...) live in
`langchain-community`, which is being sunset (no longer maintained). A loader
just produces Documents, so below we write tiny loaders ourselves. For PDFs or
web pages, read the content with a normal library (pypdf, requests +
BeautifulSoup) and wrap it in Document the same way.
"""
import csv
import tempfile
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import (CharacterTextSplitter, MarkdownHeaderTextSplitter,
                                      RecursiveCharacterTextSplitter)

# Create a few sample files to load
folder = Path(tempfile.mkdtemp())
(folder / "policy.txt").write_text(
    "Leave policy\n\nEmployees get 24 days of paid leave per year. Unused leave, up to 10 days, "
    "can be carried over to the next year.\n\nSick leave is separate: 12 days per year, and a "
    "doctor's note is needed for absences longer than 3 days.\n\nRemote work is allowed two days "
    "a week with manager approval.", encoding="utf-8")
(folder / "faq.md").write_text(
    "# Payroll\n## When is salary paid?\nOn the last working day of each month.\n"
    "## How do I get a payslip?\nDownload it from the HR portal.\n"
    "# IT\n## How do I reset my password?\nUse the self-service page or call the helpdesk.",
    encoding="utf-8")
(folder / "offices.csv").write_text("city,address,seats\nPune,12 MG Road,120\nDelhi,5 Park St,80\n",
                                    encoding="utf-8")

# 1) Loaders: functions that return Documents


def load_text(path: Path) -> list[Document]:
    """Whole file -> one Document."""
    return [Document(page_content=path.read_text(encoding="utf-8"),
                     metadata={"source": path.name})]


def load_csv(path: Path) -> list[Document]:
    """One Document per row, written as 'column: value' lines."""
    with path.open(encoding="utf-8", newline="") as f:
        return [Document(page_content="\n".join(f"{k}: {v}" for k, v in row.items()),
                         metadata={"source": path.name, "row": i})
                for i, row in enumerate(csv.DictReader(f))]


def load_folder(folder: Path, pattern: str) -> list[Document]:
    """Every matching file in a folder."""
    return [doc for path in sorted(folder.glob(pattern)) for doc in load_text(path)]


text_docs = load_text(folder / "policy.txt")
print("Text loader:", len(text_docs), "document,", len(text_docs[0].page_content), "characters")
print("Metadata:", text_docs[0].metadata)

csv_docs = load_csv(folder / "offices.csv")
print("\nCSV loader:", len(csv_docs), "documents; first:", repr(csv_docs[0].page_content))

all_txt = load_folder(folder, "*.txt")
print("Folder loader (*.txt):", [d.metadata["source"] for d in all_txt])
# Good metadata (source, page, section, date) lets you cite and filter later.

# 2) Recursive splitter (the usual default): tries paragraph breaks first,
#    then lines, then sentences/words, so chunks stay as meaningful as possible
splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=30)
chunks = splitter.split_documents(text_docs)
print(f"\nRecursive splitter: {len(chunks)} chunks (metadata is copied to each)")
for i, c in enumerate(chunks):
    print(f"  chunk {i} ({len(c.page_content)} chars): {c.page_content[:70]!r}...")

# 3) Chunk size trade-off
for size in [60, 120, 300]:
    n = len(RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=10).split_documents(text_docs))
    print(f"chunk_size={size:<5} -> {n} chunks")
# Small chunks: precise retrieval but little context each.
# Large chunks: more context but less precise, and fewer fit in the prompt.
# Common starting point: 500-1000 characters with 10-20% overlap.

# 4) A simple fixed splitter on one separator, for comparison
simple = CharacterTextSplitter(separator="\n\n", chunk_size=150, chunk_overlap=0)
print("\nSplit on blank lines:", len(simple.split_documents(text_docs)), "chunks")

# 5) Structure-aware splitting: keep Markdown headings as metadata
md_text = (folder / "faq.md").read_text(encoding="utf-8")
md_chunks = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "section"), ("##", "question")]).split_text(md_text)
print("\nMarkdown header splitter:")
for c in md_chunks:
    print(f"  {c.metadata} -> {c.page_content!r}")
# Heading metadata helps filtering and citing ("Payroll > When is salary paid?").
