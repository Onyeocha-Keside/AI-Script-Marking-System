"""
Document Parser - Extract marking guidelines from PDF/DOCX files.

Parses marking schemes and extracts:
- Question numbers
- Maximum marks per question
- Expected answers/marking points
- Special instructions
"""

import re
from typing import Any
import io
import structlog

logger = structlog.get_logger()


async def parse_guideline(content: bytes, filename: str) -> dict[str, Any]:
    """
    Parse a marking guideline document.

    Args:
        content: Raw file bytes
        filename: Original filename (for type detection)

    Returns:
        Parsed guideline structure
    """
    filename_lower = filename.lower()

    if filename_lower.endswith(".pdf"):
        return await parse_pdf_guideline(content)
    elif filename_lower.endswith((".docx", ".doc")):
        return await parse_docx_guideline(content)
    elif filename_lower.endswith(".txt"):
        return parse_text_guideline(content.decode("utf-8"))
    else:
        # Try to parse as text
        try:
            text = content.decode("utf-8")
            return parse_text_guideline(text)
        except UnicodeDecodeError:
            raise ValueError(f"Unsupported file format: {filename}")


async def parse_pdf_guideline(content: bytes) -> dict[str, Any]:
    """Parse marking guideline from PDF."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))

    # Extract text from all pages
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n\n"

    return parse_text_guideline(full_text)


async def parse_docx_guideline(content: bytes) -> dict[str, Any]:
    """Parse marking guideline from DOCX."""
    from docx import Document

    doc = Document(io.BytesIO(content))

    # Extract text from paragraphs
    full_text = ""
    for para in doc.paragraphs:
        full_text += para.text + "\n"

    # Extract text from tables (common in marking schemes)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text for cell in row.cells)
            full_text += row_text + "\n"

    return parse_text_guideline(full_text)


def parse_text_guideline(text: str) -> dict[str, Any]:
    """
    Parse marking guideline from plain text.
    Extracts questions, marks, and expected answers.
    """
    result = {
        "raw_text": text,
        "questions": [],
        "total_marks": 0,
        "instructions": [],
    }

    # Common patterns for question detection
    question_patterns = [
        # "Question 1 (10 marks)" or "Q1. (10)"
        r"(?:Question|Q)\s*(\d+)[.:)]*\s*(?:\((\d+)\s*(?:marks?)?\))?",
        # "1. (5 marks)" or "1(a) [5]"
        r"^(\d+)[.)]\s*(?:\([a-z]\))?\s*(?:[\[(](\d+)[\])])?",
        # "No. 1 - 10 marks"
        r"(?:No\.?|Number)\s*(\d+)\s*[-:]\s*(\d+)\s*marks?",
    ]

    # Common patterns for marking points
    mark_patterns = [
        r"(\d+)\s*(?:marks?|pts?|points?)",
        r"[\[(](\d+)[\])]",
        r"Award\s*(\d+)",
    ]

    lines = text.split("\n")
    current_question = None
    current_content = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Check for question start
        question_found = False
        for pattern in question_patterns:
            match = re.search(pattern, line, re.IGNORECASE)
            if match:
                # Save previous question
                if current_question:
                    current_question["marking_points"] = "\n".join(current_content)
                    result["questions"].append(current_question)

                # Start new question
                q_num = int(match.group(1))
                marks = int(match.group(2)) if match.group(2) else 0

                current_question = {
                    "question_number": q_num,
                    "max_marks": marks,
                    "marking_points": "",
                }
                current_content = [line]
                question_found = True
                break

        if not question_found and current_question:
            # Add line to current question content
            current_content.append(line)

            # Try to extract marks if not found
            if current_question["max_marks"] == 0:
                for pattern in mark_patterns:
                    match = re.search(pattern, line, re.IGNORECASE)
                    if match:
                        current_question["max_marks"] = int(match.group(1))
                        break

    # Save last question
    if current_question:
        current_question["marking_points"] = "\n".join(current_content)
        result["questions"].append(current_question)

    # Calculate total marks
    result["total_marks"] = sum(q["max_marks"] for q in result["questions"])

    # Extract general instructions (lines before first question)
    instruction_text = text.split(result["questions"][0]["marking_points"])[0] if result["questions"] else ""
    result["instructions"] = [
        line.strip() for line in instruction_text.split("\n")
        if line.strip() and len(line.strip()) > 10
    ]

    logger.info(
        "Guideline parsed",
        questions_found=len(result["questions"]),
        total_marks=result["total_marks"],
    )

    return result


def format_guideline_for_prompt(guideline: dict) -> str:
    """
    Format parsed guideline for use in LLM prompt.
    Creates a clear, structured marking scheme.
    """
    output = []

    if guideline.get("instructions"):
        output.append("GENERAL INSTRUCTIONS:")
        for instruction in guideline["instructions"][:5]:  # Limit instructions
            output.append(f"- {instruction}")
        output.append("")

    output.append("MARKING SCHEME:")
    output.append("")

    for q in guideline.get("questions", []):
        output.append(f"QUESTION {q['question_number']} ({q['max_marks']} marks)")
        output.append("-" * 40)
        output.append(q.get("marking_points", "See original document"))
        output.append("")

    if not guideline.get("questions"):
        # Fall back to raw text
        output.append(guideline.get("raw_text", "No marking scheme provided"))

    return "\n".join(output)


def extract_answer_key(guideline: dict) -> dict[int, list[str]]:
    """
    Extract expected answers/key points for each question.
    Useful for objective questions.
    """
    answer_key = {}

    for q in guideline.get("questions", []):
        q_num = q["question_number"]
        marking_points = q.get("marking_points", "")

        # Extract key points (look for bullet points, numbered items, etc.)
        points = []

        # Pattern: "- point" or "* point" or "• point"
        bullet_matches = re.findall(r"[-*•]\s*(.+)", marking_points)
        points.extend(bullet_matches)

        # Pattern: "(a) point" or "(i) point"
        letter_matches = re.findall(r"\([a-z]\)\s*(.+)", marking_points, re.IGNORECASE)
        points.extend(letter_matches)

        # Pattern: "Award X marks for: point"
        award_matches = re.findall(r"Award.*?for[:\s]+(.+)", marking_points, re.IGNORECASE)
        points.extend(award_matches)

        # Clean up points
        points = [p.strip() for p in points if p.strip()]

        if points:
            answer_key[q_num] = points

    return answer_key
