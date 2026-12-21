"""
chunker.py — Document chunking strategies for DataPulse AI.

WHY DIFFERENT STRATEGIES?
  Different document types have fundamentally different structures.
  A one-size-fits-all character splitter ignores this and produces
  badly formed chunks that hurt retrieval quality.

  Examples of what goes wrong with fixed character splitting:
    - A legal PDF gets split mid-clause at character 500
    - A Markdown doc splits a heading from its content
    - A research paper splits an equation from its explanation

  The solution is to route each document to the chunking strategy
  that respects its natural structure.

STRATEGY OVERVIEW:
  fixed      → Split every N characters (legacy, fast, imprecise)
  recursive  → Try paragraph → sentence → word → character (smart default)
  markdown   → Split on # headers first, then recurse within sections
  structure  → Detect section headers in PDFs, split on those

ROUTING (auto mode):
  .pdf  → structure-aware → falls back to recursive
  .md   → markdown-aware  → falls back to recursive
  .txt  → recursive
  other → recursive
"""

import re
import logging

logger = logging.getLogger(__name__)


# ── Strategy 1: Fixed Character (legacy) ─────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    """
    Original fixed character chunking — kept for backwards compatibility.

    Splits text every chunk_size characters, walking back to the last
    space to avoid breaking words. Simple and fast but ignores semantic
    and structural boundaries.

    Use this when you need predictable, consistent chunk sizes and
    don't care about preserving document structure.

    Args:
        text:          Full document text to split.
        chunk_size:    Max characters per chunk.
        chunk_overlap: Characters shared between consecutive chunks.

    Returns:
        List of text chunks.
    """
    if not text or not text.strip():
        logger.warning("chunk_text received empty input")
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than "
            f"chunk_size ({chunk_size})"
        )

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size

        # Walk back to the last space to avoid breaking a word
        if end < text_length:
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start += chunk_size - chunk_overlap

    logger.debug(f"Fixed chunking: {len(chunks)} chunks")
    return chunks


# ── Strategy 2: Recursive Character Splitting ─────────────────────────────────

def chunk_recursive(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    """
    Recursive character splitting — the smart default for plain text.

    WHY THIS IS BETTER THAN FIXED SPLITTING:
      Instead of blindly cutting every N characters, we try to split
      on natural language boundaries in this order:
        1. Paragraphs  (\n\n) — strongest boundary, split here first
        2. Lines       (\n)   — single line breaks
        3. Sentences   (. )   — sentence endings
        4. Words       ( )    — word boundaries
        5. Characters  ()     — absolute last resort

      We only move to the next level if the current chunk is still
      too large. This means a 200-character paragraph stays together
      as one chunk rather than being split mid-sentence.

    ANALOGY:
      Fixed splitting is like cutting a book every 500 letters.
      Recursive splitting is like cutting between chapters first,
      then between paragraphs, then between sentences — only going
      smaller when you have to.

    Args:
        text:          Full document text to split.
        chunk_size:    Max characters per chunk.
        chunk_overlap: Characters shared between consecutive chunks.

    Returns:
        List of text chunks that respect natural language boundaries.
    """
    if not text or not text.strip():
        return []

    # Separators tried in order — most structure-preserving first
    separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(text: str, separators: list[str]) -> list[str]:
        """Recursively split text using the next available separator."""
        if not separators:
            # No more separators — fall back to fixed character split
            return chunk_text(text, chunk_size, chunk_overlap)

        separator = separators[0]
        remaining_separators = separators[1:]

        # If text fits in one chunk, no splitting needed
        if len(text) <= chunk_size:
            return [text.strip()] if text.strip() else []

        # Split on the current separator
        if separator:
            parts = text.split(separator)
        else:
            parts = list(text)

        chunks = []
        current = ""

        for part in parts:
            candidate = current + (separator if current else "") + part

            if len(candidate) <= chunk_size:
                # Still fits — keep building the current chunk
                current = candidate
            else:
                # Current chunk is full — save it and start a new one
                if current.strip():
                    if len(current) > chunk_size:
                        # Current chunk itself is too large — recurse
                        chunks.extend(_split(current, remaining_separators))
                    else:
                        chunks.append(current.strip())

                # Start new chunk — handle overlap
                if chunk_overlap > 0 and chunks:
                    # Take the last chunk_overlap characters as the start
                    # of the next chunk to preserve context
                    overlap_text = chunks[-1][-chunk_overlap:]
                    current = overlap_text + (separator if overlap_text else "") + part
                else:
                    current = part

        # Don't forget the last chunk
        if current.strip():
            if len(current) > chunk_size:
                chunks.extend(_split(current, remaining_separators))
            else:
                chunks.append(current.strip())

        return [c for c in chunks if c.strip()]

    result = _split(text, separators)
    logger.debug(f"Recursive chunking: {len(result)} chunks")
    return result


# ── Strategy 3: Markdown-Aware Splitting ─────────────────────────────────────

def _merge_heading_only_sections(sections: list[str]) -> list[str]:
    """
    Attach sections that contain only headings to the section after them.

    "# Project Falcon\n\n## Summary\nFalcon is..." would otherwise produce
    a chunk that is just "# Project Falcon": it matches many questions but
    carries no information, wasting a retrieval slot.
    """
    merged: list[str] = []
    carry = ""
    for section in sections:
        section = section.strip()
        if not section:
            continue
        if all(line.lstrip().startswith("#") for line in section.splitlines() if line.strip()):
            carry = f"{carry}\n{section}".strip()
            continue
        merged.append(f"{carry}\n{section}".strip() if carry else section)
        carry = ""
    if carry:  # trailing headings with nothing after them
        if merged:
            merged[-1] = f"{merged[-1]}\n{carry}"
        else:
            merged.append(carry)
    return merged


def chunk_markdown(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    """
    Markdown-aware chunking — respects header structure.

    WHY THIS MATTERS FOR MARKDOWN:
      Markdown documents use # headers to define sections.
      Fixed or recursive splitting might separate a header from
      the content it introduces, creating a chunk that says
      "## Installation" with no installation instructions.

      This strategy splits on headers FIRST, keeping each section
      together. Only if a section is still too large does it
      fall back to recursive splitting within that section.

    WHAT IT PRODUCES:
      # Introduction        → one chunk (header + intro text)
      ## Getting Started    → one chunk (header + setup text)
      ## API Reference      → split further if long

    Args:
        text:          Markdown document text.
        chunk_size:    Max characters per chunk.
        chunk_overlap: Characters shared between consecutive chunks.

    Returns:
        List of chunks that keep headers with their content.
    """
    if not text or not text.strip():
        return []

    # Match any level of Markdown header (# ## ### etc.)
    # We split BEFORE the header so the header starts a new chunk
    header_pattern = re.compile(r'(?=^#{1,6}\s)', re.MULTILINE)
    sections = _merge_heading_only_sections(header_pattern.split(text))

    chunks = []
    for section in sections:
        section = section.strip()
        if not section:
            continue

        if len(section) <= chunk_size:
            # Section fits in one chunk — keep it together
            chunks.append(section)
        else:
            # Section is too large — recurse with recursive splitting
            # but prefix each sub-chunk with the section header so
            # the heading context is never lost
            header_match = re.match(r'^(#{1,6}\s+.+?)(\n|$)', section)
            header = header_match.group(0).strip() if header_match else ""
            sub_chunks = chunk_recursive(section, chunk_size, chunk_overlap)

            for i, sub_chunk in enumerate(sub_chunks):
                # Add header context to sub-chunks that don't start with it
                if i > 0 and header and not sub_chunk.startswith("#"):
                    chunks.append(f"{header}\n{sub_chunk}")
                else:
                    chunks.append(sub_chunk)

    logger.debug(f"Markdown chunking: {len(chunks)} chunks")
    return chunks


# ── Strategy 4: Structure-Aware PDF Chunking ──────────────────────────────────

def chunk_by_structure(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    """
    Structure-aware chunking for PDFs and formal documents.

    WHY PDFs NEED SPECIAL TREATMENT:
      PDFs often have explicit structural markers — numbered sections,
      clause headings, chapter titles, ALL CAPS headers. These markers
      signal meaningful boundaries that fixed splitting ignores entirely.

      Examples:
        "CLAUSE 1. DEFINITIONS"   → legal contract section
        "1. Introduction"         → report or paper section
        "CHAPTER 3"               → book chapter
        "Article 4 —"             → formal document section

      By detecting these patterns, we can split at real section
      boundaries rather than arbitrary character counts.

    FALLBACK:
      If no structural markers are detected (unstructured PDFs,
      scanned text, simple documents), falls back to recursive
      splitting automatically.

    Args:
        text:          Extracted PDF text.
        chunk_size:    Max characters per chunk.
        chunk_overlap: Characters shared between consecutive chunks.

    Returns:
        List of chunks aligned to document structure where possible.
    """
    if not text or not text.strip():
        return []

    # Patterns that signal a new section in formal documents
    # Order matters — more specific patterns first
    section_patterns = [
        # Numbered sections: "1.", "1.1", "1.1.1"
        r'^\d+(\.\d+)*\.?\s+[A-Z]',
        # ALL CAPS headers (at least 3 words): "TERMS AND CONDITIONS"
        r'^[A-Z][A-Z\s]{10,}$',
        # "CLAUSE N", "ARTICLE N", "SECTION N", "CHAPTER N"
        r'^(CLAUSE|ARTICLE|SECTION|CHAPTER|PART)\s+\d+',
        # Roman numerals: "I.", "II.", "III."
        r'^(I|II|III|IV|V|VI|VII|VIII|IX|X)+\.\s+',
    ]

    combined_pattern = re.compile(
        '|'.join(f'({p})' for p in section_patterns),
        re.MULTILINE
    )

    lines = text.split('\n')
    sections = []
    current_section = []

    for line in lines:
        if combined_pattern.match(line.strip()) and current_section:
            # Found a new section header — save what we have
            sections.append('\n'.join(current_section).strip())
            current_section = [line]
        else:
            current_section.append(line)

    # Don't forget the last section
    if current_section:
        sections.append('\n'.join(current_section).strip())

    # Filter out empty sections
    sections = [s for s in sections if s.strip()]

    if len(sections) <= 1:
        # No structure detected — fall back to recursive splitting
        logger.debug("No document structure detected, falling back to recursive")
        return chunk_recursive(text, chunk_size, chunk_overlap)

    # Pack consecutive short sections together up to chunk_size, so lines
    # such as a table of contents ("47. Votes of joint holders of shares.")
    # don't each become a tiny chunk that outranks real content at query time.
    chunks = []
    buffer = ""
    for section in sections:
        if len(section) > chunk_size:
            # Section too large — flush, then recurse within it
            if buffer:
                chunks.append(buffer)
                buffer = ""
            chunks.extend(chunk_recursive(section, chunk_size, chunk_overlap))
        elif not buffer:
            buffer = section
        elif len(buffer) + 2 + len(section) <= chunk_size:
            buffer = f"{buffer}\n\n{section}"
        else:
            chunks.append(buffer)
            buffer = section
    if buffer:
        chunks.append(buffer)

    logger.debug(f"Structure-aware chunking: {len(chunks)} chunks from {len(sections)} sections")
    return chunks


# ── Router — picks strategy based on file type ────────────────────────────────

def chunk_document(
    text: str,
    file_type: str,
    filename: str = "",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    strategy: str = "auto",
) -> list[str]:
    """
    Route text to the appropriate chunking strategy.

    This is the main entry point for chunking in DataPulse AI.
    Ingest routes should call this instead of chunk_text() directly.

    Strategy selection (when strategy="auto"):
      .pdf  → chunk_by_structure() → falls back to chunk_recursive()
      .md   → chunk_markdown()     → falls back to chunk_recursive()
      .txt  → chunk_recursive()
      other → chunk_recursive()

    Args:
        text:          Full extracted document text.
        file_type:     "pdf", "text", or "markdown"
                       (as set by the ingest route).
        filename:      Original filename — used to detect .md extension.
        chunk_size:    Max characters per chunk.
        chunk_overlap: Characters shared between consecutive chunks.
        strategy:      "auto" | "recursive" | "fixed"
                       Override auto-selection with a specific strategy.

    Returns:
        List of text chunks ready for embedding.
    """
    if not text or not text.strip():
        logger.warning("chunk_document received empty text")
        return []

    # Manual strategy override
    if strategy == "fixed":
        logger.info(f"Chunking strategy: fixed (manual override)")
        return chunk_text(text, chunk_size, chunk_overlap)

    if strategy == "recursive":
        logger.info(f"Chunking strategy: recursive (manual override)")
        return chunk_recursive(text, chunk_size, chunk_overlap)

    # Auto strategy selection based on file type
    is_markdown = filename.endswith(".md") or file_type == "markdown"
    is_pdf = file_type == "pdf"

    if is_pdf:
        logger.info(f"Chunking strategy: structure-aware (PDF)")
        chunks = chunk_by_structure(text, chunk_size, chunk_overlap)

    elif is_markdown:
        logger.info(f"Chunking strategy: markdown-aware (.md)")
        chunks = chunk_markdown(text, chunk_size, chunk_overlap)

    else:
        logger.info(f"Chunking strategy: recursive (plain text)")
        chunks = chunk_recursive(text, chunk_size, chunk_overlap)

    logger.info(f"Chunking complete — {len(chunks)} chunks from {len(text):,} characters")
    return chunks


# ── Text Extraction (unchanged) ───────────────────────────────────────────────

def extract_text_from_file(content: bytes, file_type: str) -> str:
    """
    Extract plain text from uploaded file bytes.

    Supports:
      - "text" / "markdown" : UTF-8 text files (.txt, .md)
      - "pdf"               : PDF files parsed with pypdf

    Args:
        content:   Raw file bytes from the upload.
        file_type: "text", "markdown", or "pdf".

    Returns:
        Extracted plain text string.

    Raises:
        ValueError: If file type unsupported or extraction fails.
    """
    if file_type in ("text", "markdown"):
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(f"File is not valid UTF-8 text: {e}") from e

    elif file_type == "pdf":
        try:
            import io
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(content))
            pages_text = []

            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    pages_text.append(page_text)
                else:
                    logger.warning(
                        f"PDF page {page_num + 1} yielded no text "
                        "(may be scanned/image-based)"
                    )

            full_text = "\n\n".join(pages_text)

            if not full_text.strip():
                raise ValueError(
                    "PDF appears to contain no extractable text. "
                    "Scanned PDFs (images) are not supported."
                )

            return full_text

        except Exception as e:
            raise ValueError(f"Failed to parse PDF: {e}") from e

    else:
        raise ValueError(
            f"Unsupported file type: '{file_type}'. "
            "Supported types: 'text', 'markdown', 'pdf'"
        )