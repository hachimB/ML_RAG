from pypdf import PdfReader
from langchain_core.documents import Document
import re
import config
from langchain_text_splitters import RecursiveCharacterTextSplitter
from vectorstore import get_vectorstore
from langchain_classic.indexes import SQLRecordManager, index




# STEP 1 - PART 1

def load_book(book_id: str) -> list[Document]:
    """Return one Document per useful page, with book/page/page_label/chapter/section metadata."""
    reader = PdfReader(config.BOOKS[book_id])
    documents = []

    page_chap_sec = chapter_map(reader)
    for index, page in enumerate(reader.pages):
        
        chapter, section = page_chap_sec[index]
        if chapter.upper() in config.SKIP_CHAPTERS:
            continue
        
        page_content = page.extract_text()
        if page_content is None or len(page_content) < 200:
            continue

        page_content = clean(page_content)

        doc = Document(page_content=page_content, metadata={"source": book_id, "book": book_id, "page": index+1, "page_label": reader.page_labels[index], "chapter": chapter, "section": section})
        documents.append(doc)
    
    return documents


# STEP 2 - PART 1

def chunk(pages: list[Document]) -> list[Document]:
    """Split pages into chunks and prefix each one with a [book | chapter | section] header."""
    chunks = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP).split_documents(pages)
    for doc in chunks:
        metadata = doc.metadata

        book_id = metadata["book"]
        book_title = config.BOOK_TITLES[book_id]

        chapter = metadata.get("chapter", "")
        section = metadata.get("section", "")

        # only non-empty parts -> no "| ]" when a page has no section
        header = "[" + " | ".join(part for part in (book_title, chapter, section) if part) + "]"

        doc.page_content = f"{header}\n{doc.page_content}"

    return chunks


# STEP 3 - PART 1

def index_chunks(chunks) -> dict:
    vectorstore = get_vectorstore()

    record_manager = SQLRecordManager(
        namespace=config.COLLECTION,
        db_url=config.PGVECTOR_CONNECTION_STRING
    )
    record_manager.create_schema()

    return index(
        chunks,
        record_manager,
        vectorstore, 
        cleanup="scoped_full",
        source_id_key="source"
        )



    












########################### HELPER FUNCTIONS ##########################################################################
# load_book()
def collect_marks(reader: PdfReader) -> list[tuple[int, int, str]]:
    
    """Return the PDF outline bookmarks as (page_index, level, title), sorted by page.
    page_index starts at 0. Only levels 0-2 are kept; bookmarks without a page are skipped."""
    marks = []
    def walk(items, level):
        if level <= 2:
            for item in items:
                if isinstance(item, list):
                    walk(item, level+1)
                else:
                    page = reader.get_destination_page_number(item)
                    if page is None:
                        continue
                    marks.append((page, level, item.title))
    walk(reader.outline, 0)
    return sorted(marks, key=lambda m: (m[0], m[1]))





# load_book()
def chapter_map(reader: PdfReader) -> dict[int, tuple[str, str]]:
    """Return {page_index: (chapter, section)} for every page. 'Part ...' levels are skipped."""
    marks = collect_marks(reader)
    cursor = 0
    path = ["", "", ""]
    result = {}

    for page in range(len(reader.pages)):
        while cursor < len(marks) and marks[cursor][0] <= page:
            _, level, title = marks[cursor]
            path[level] = title

            for deeper_level in range(level + 1, 3):
                path[deeper_level] = ""

            cursor += 1

        titles = [title for title in path if title and not title.startswith("Part ")]

        chapter = titles[0] if len(titles) > 0 else ""
        section = titles[1] if len(titles) > 1 else ""

        result[page] = (chapter, section)

    return result




# load_book()
def clean(text: str) -> str:
    """Fix PDF extraction noise: hyphenated line breaks, repeated spaces, extra blank lines."""
    # "-" = keyboard hyphen (U+002D), "‐" = typographic hyphen used by O'Reilly (Géron)
    text = re.sub(r"(\w)[-‐]\s*\n\s*(\w)", r"\1\2", text)

    text = re.sub(r"[ \t]+", " ", text)

    text = re.sub(r"\n{3,}", "\n\n", text)

    text = re.sub(r"\x00", "", text)
  
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    
    return text.strip()







if __name__ == "__main__":
    # Dry run: parse + clean + chunk every book, print stats. Tests live in tests/ (run: pytest -q)
    total = 0
    for book_id in config.BOOKS:
        pages = load_book(book_id)
        chunks = chunk(pages)
        indexing = index_chunks(chunks)
        total += len(chunks)
        print(f"{book_id:15} pages={len(pages):4}  chunks={len(chunks):5} indexing={indexing}")
    print(f"TOTAL chunks = {total}")
