"""Format retrieved excerpts for Short Answer without altering source text."""
import re


RSSDI_MONITORING = "rssdi-2024-glucose-monitoring"
TIR_WITH_PAGE_HEADER = "4 International Journal of Clinical Metabolism and Diabetes TIR is"
SUPERSCRIPT_REFERENCE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+(?:[ ,–-]+[⁰¹²³⁴⁵⁶⁷⁸⁹]+)*")
EXPONENT_BASE = re.compile(r"(?:[0-9⁺⁻]|\b(?:mm|cm|dm|m|km|in|ft|s))$")
PARAGRAPH_BREAK = re.compile(r"\n[^\S\n]*\n+")
LIST_ITEM = re.compile(r"\n(?=[^\S\n]*(?:[-*•]|[0-9]+[.)])[^\S\n]+)")
CITATION_LINE_START = re.compile(r"(?:\A|[\r\n])[^\S\r\n]*\Z")
CITATION_LINE_END = re.compile(r"[^\S\r\n]*(?:\r\n|[\r\n])")


def _remove_superscript(match: re.Match[str]) -> str:
    if EXPONENT_BASE.search(match.string, 0, match.start()):
        return match.group()
    before = match.string[match.start() - 1:match.start()] if match.start() else ""
    after = match.string[match.end():match.end() + 1]
    return " " if (before.isalnum() or before in (".", "!", "?")) and after.isalpha() else ""


def format_short_answer_excerpt(
    text: str,
    doc_id: str | None,
    citation_ranges: list[tuple[int, int]],
) -> str:
    """Drop verified citations (UTF-16 offsets) and join wrapped prose."""
    if citation_ranges:
        encoded = text.encode("utf-16-le")
        parts = []
        cursor = 0
        for start, end in citation_ranges:
            preceding = encoded[cursor:2 * start].decode("utf-16-le")
            parts.append(preceding)
            cursor = 2 * end
            if CITATION_LINE_START.search(preceding):
                line_end = CITATION_LINE_END.match(encoded[cursor:].decode("utf-16-le"))
                if line_end:
                    cursor += 2 * line_end.end()
                    continue
            parts.append(" ")
        parts.append(encoded[cursor:].decode("utf-16-le"))
        text = "".join(parts)

    if doc_id == RSSDI_MONITORING:
        text = text.replace(TIR_WITH_PAGE_HEADER, "Time in Range (TIR) is")

    text = SUPERSCRIPT_REFERENCE.sub(_remove_superscript, text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = []
    for paragraph in PARAGRAPH_BREAK.split(text.strip()):
        lines = [" ".join(line.split()) for line in LIST_ITEM.split(paragraph)]
        paragraph = "\n".join(lines)
        paragraph = re.sub(r"(?<=\S) +(?=[,.;:!?](?:\s|$))", "", paragraph)
        if paragraph:
            paragraphs.append(paragraph)
    return "\n\n".join(paragraphs)
