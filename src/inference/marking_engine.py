"""
Marking Engine - Core logic for AI-powered script marking.

Optimizations:
1. Structured prompts for consistent output parsing
2. Prefix caching - common guideline prefix is cached
3. Batch processing for multiple questions/scripts
4. Confidence scoring for quality control
"""

import json
import time
import re
from typing import Optional
import base64
import structlog

from .vllm_engine import inference_engine
from ..models.schemas import QuestionResult, ScriptResult, SingleScriptRequest
from ..config import get_settings, MODEL_CONFIGS

settings = get_settings()
logger = structlog.get_logger()


# ============ Prompt Templates ============

SYSTEM_PROMPT = """You are an expert examination script marker for {subject}.
You must mark student answers strictly according to the provided marking scheme.

MARKING RULES:
1. Award marks ONLY for points explicitly mentioned in the marking scheme
2. Partial marks are allowed where the scheme permits
3. Ignore grammar/spelling unless specifically penalized in the scheme
4. Be consistent and objective
5. Provide brief, constructive feedback

OUTPUT FORMAT (JSON):
{{
    "question_number": <int>,
    "awarded_marks": <float>,
    "max_marks": <int>,
    "key_points_found": ["point1", "point2"],
    "key_points_missing": ["point1", "point2"],
    "feedback": "<brief constructive feedback>",
    "confidence": <float 0-1>
}}
"""

MARKING_PROMPT_TEMPLATE = """
## MARKING SCHEME FOR QUESTION {question_number}
Maximum Marks: {max_marks}

{marking_scheme}

---

## STUDENT'S ANSWER
{student_answer}

---

Mark this answer according to the scheme above. Output ONLY valid JSON.
"""

BATCH_MARKING_PROMPT = """
## MARKING SCHEME
{marking_scheme}

---

## STUDENT ANSWERS TO MARK
{answers_section}

---

Mark ALL answers above. Output a JSON array with one object per question:
[
    {{"question_number": 1, "awarded_marks": X, "max_marks": Y, "feedback": "...", "confidence": 0.X}},
    ...
]
"""

VISION_MARKING_PROMPT = """
You are marking examination scripts. The image(s) show student handwritten answers.

## MARKING SCHEME
Subject: {subject}
{marking_scheme}

---

INSTRUCTIONS:
1. First, read and transcribe the student's handwritten answer from the image
2. Then, mark according to the scheme above
3. Output your assessment as JSON

OUTPUT FORMAT:
{{
    "transcribed_answer": "<what you read from the image>",
    "questions": [
        {{
            "question_number": <int>,
            "awarded_marks": <float>,
            "max_marks": <int>,
            "feedback": "<brief feedback>",
            "confidence": <float 0-1>
        }}
    ],
    "reading_confidence": <float 0-1 for OCR accuracy>
}}
"""


# ============ Marking Functions ============

async def mark_script(
    student_id: str,
    subject: str,
    guideline: dict,
    image_urls: list[str],
) -> ScriptResult:
    """
    Mark a complete student script.

    Args:
        student_id: Student identifier
        subject: Subject being marked
        guideline: Parsed marking guideline
        image_urls: URLs/paths to script images

    Returns:
        Complete marking result
    """
    start_time = time.time()

    # Load images
    images = await load_images(image_urls)

    # Get marking scheme text
    marking_scheme = guideline.get("parsed_content", {}).get("raw_text", "")
    if not marking_scheme:
        marking_scheme = json.dumps(guideline.get("parsed_content", {}), indent=2)

    # Build prompt for vision-language model
    prompt = VISION_MARKING_PROMPT.format(
        subject=subject,
        marking_scheme=marking_scheme,
    )

    # Generate marking
    response = await inference_engine.generate(
        prompt=prompt,
        images=images,
        max_tokens=2000,
        temperature=0.1,  # Low temperature for consistent marking
    )

    # Parse response
    result = parse_marking_response(response, student_id, subject)

    result.processing_time_ms = int((time.time() - start_time) * 1000)
    result.model_used = settings.llm_provider

    logger.info(
        "Script marked",
        student_id=student_id,
        subject=subject,
        total_marks=result.total_marks,
        time_ms=result.processing_time_ms,
    )

    return result


async def mark_script_sync(
    student_id: str,
    subject: str,
    guideline_text: str,
    images_base64: list[str],
    question_numbers: Optional[list[int]] = None,
) -> ScriptResult:
    """
    Synchronous marking with inline data (for direct API calls).
    """
    start_time = time.time()

    # Decode base64 images
    images = [base64.b64decode(img) for img in images_base64]

    # Build prompt
    prompt = VISION_MARKING_PROMPT.format(
        subject=subject,
        marking_scheme=guideline_text,
    )

    if question_numbers:
        prompt += f"\n\nNOTE: Only mark questions: {question_numbers}"

    # Generate
    response = await inference_engine.generate(
        prompt=prompt,
        images=images,
        max_tokens=2000,
        temperature=0.1,
    )

    result = parse_marking_response(response, student_id, subject)
    result.processing_time_ms = int((time.time() - start_time) * 1000)
    result.model_used = settings.llm_provider

    return result


async def mark_scripts_batch(
    scripts: list[SingleScriptRequest],
    guideline: dict,
    mode: str = "balanced",
) -> list[ScriptResult]:
    """
    Mark multiple scripts in an optimized batch.

    This leverages vLLM's continuous batching for maximum throughput.
    """
    start_time = time.time()
    config = MODEL_CONFIGS[mode]

    # Get marking scheme
    marking_scheme = guideline.get("parsed_content", {}).get("raw_text", "")
    if not marking_scheme:
        marking_scheme = json.dumps(guideline.get("parsed_content", {}), indent=2)

    # Prepare all prompts and images
    prompts = []
    images_list = []

    for script in scripts:
        images = await load_images(script.image_urls)
        images_list.append(images)

        prompt = VISION_MARKING_PROMPT.format(
            subject=script.subject,
            marking_scheme=marking_scheme,
        )
        prompts.append(prompt)

    # Batch generate - vLLM handles efficient batching
    responses = await inference_engine.generate_batch(
        prompts=prompts,
        images_list=images_list,
        max_tokens=2000,
        temperature=0.1,
    )

    # Parse all results
    results = []
    for i, (script, response) in enumerate(zip(scripts, responses)):
        try:
            result = parse_marking_response(response, script.student_id, script.subject)
            result.processing_time_ms = int((time.time() - start_time) * 1000 / len(scripts))
            result.model_used = f"{settings.llm_provider}_{mode}"
            results.append(result)
        except Exception as e:
            logger.error("Failed to parse marking result", index=i, error=str(e))
            # Return error result
            results.append(ScriptResult(
                student_id=script.student_id,
                subject=script.subject,
                questions=[],
                total_marks=0,
                max_total_marks=0,
                percentage=0,
                processing_time_ms=0,
                model_used=settings.llm_provider,
            ))

    batch_time = int((time.time() - start_time) * 1000)
    logger.info(
        "Batch marking complete",
        scripts_count=len(scripts),
        mode=mode,
        total_time_ms=batch_time,
        avg_time_ms=batch_time // len(scripts) if scripts else 0,
    )

    return results


async def mark_with_ocr(
    student_id: str,
    subject: str,
    guideline: dict,
    image_urls: list[str],
) -> ScriptResult:
    """
    Two-stage marking: OCR first, then LLM marking.
    Use this if vision model accuracy is insufficient.
    """
    from ..workers.ocr_worker import extract_text_from_images

    start_time = time.time()

    # Stage 1: OCR
    images = await load_images(image_urls)
    extracted_text = await extract_text_from_images(images)

    # Stage 2: Text-based marking
    marking_scheme = guideline.get("parsed_content", {}).get("raw_text", "")

    prompt = BATCH_MARKING_PROMPT.format(
        marking_scheme=marking_scheme,
        answers_section=extracted_text,
    )

    response = await inference_engine.generate(
        prompt=prompt,
        images=None,  # Text-only, no images
        max_tokens=2000,
        temperature=0.1,
    )

    result = parse_marking_response(response, student_id, subject)
    result.processing_time_ms = int((time.time() - start_time) * 1000)
    result.model_used = f"{settings.llm_provider}_with_ocr"

    return result


# ============ Helper Functions ============

async def load_images(image_urls: list[str]) -> list[bytes]:
    """Load images from URLs or file paths."""
    import aiofiles
    import httpx

    images = []

    for url in image_urls:
        if url.startswith(("http://", "https://")):
            # Remote URL
            async with httpx.AsyncClient() as client:
                response = await client.get(url)
                response.raise_for_status()
                images.append(response.content)
        else:
            # Local file path
            async with aiofiles.open(url, "rb") as f:
                images.append(await f.read())

    # Optionally preprocess images for better OCR/vision
    if settings.enable_image_preprocessing:
        images = [preprocess_image(img) for img in images]

    return images


def preprocess_image(image_bytes: bytes) -> bytes:
    """
    Preprocess image for better model understanding.
    - Resize if too large
    - Enhance contrast
    - Convert to optimal format
    """
    from PIL import Image
    import io

    img = Image.open(io.BytesIO(image_bytes))

    # Resize if too large (saves processing time)
    max_size = settings.image_max_size
    if max(img.size) > max_size:
        ratio = max_size / max(img.size)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    # Convert to RGB if needed
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Save as JPEG with optimal quality
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=settings.image_quality, optimize=True)

    return buffer.getvalue()


def parse_marking_response(response: str, student_id: str, subject: str) -> ScriptResult:
    """
    Parse the LLM response into a structured ScriptResult.
    Handles various response formats robustly.
    """
    questions = []
    total_marks = 0
    max_total = 0

    try:
        # Try to extract JSON from response
        json_match = re.search(r'\{[\s\S]*\}|\[[\s\S]*\]', response)
        if json_match:
            data = json.loads(json_match.group())

            # Handle different response formats
            if isinstance(data, list):
                # Array of question results
                for q in data:
                    qr = QuestionResult(
                        question_number=q.get("question_number", 0),
                        max_marks=q.get("max_marks", 0),
                        awarded_marks=q.get("awarded_marks", 0),
                        feedback=q.get("feedback", ""),
                        confidence=q.get("confidence", 0.8),
                        extracted_text=q.get("transcribed_answer"),
                    )
                    questions.append(qr)
                    total_marks += qr.awarded_marks
                    max_total += qr.max_marks

            elif isinstance(data, dict):
                # Single question or nested format
                if "questions" in data:
                    for q in data["questions"]:
                        qr = QuestionResult(
                            question_number=q.get("question_number", 0),
                            max_marks=q.get("max_marks", 0),
                            awarded_marks=q.get("awarded_marks", 0),
                            feedback=q.get("feedback", ""),
                            confidence=q.get("confidence", 0.8),
                            extracted_text=data.get("transcribed_answer"),
                        )
                        questions.append(qr)
                        total_marks += qr.awarded_marks
                        max_total += qr.max_marks
                else:
                    # Single question
                    qr = QuestionResult(
                        question_number=data.get("question_number", 1),
                        max_marks=data.get("max_marks", 0),
                        awarded_marks=data.get("awarded_marks", 0),
                        feedback=data.get("feedback", ""),
                        confidence=data.get("confidence", 0.8),
                        extracted_text=data.get("transcribed_answer"),
                    )
                    questions.append(qr)
                    total_marks = qr.awarded_marks
                    max_total = qr.max_marks

    except json.JSONDecodeError as e:
        logger.warning("Failed to parse JSON response", error=str(e))
        # Create a fallback result
        questions.append(QuestionResult(
            question_number=0,
            max_marks=0,
            awarded_marks=0,
            feedback=f"Parsing error: {response[:200]}",
            confidence=0.0,
        ))

    percentage = (total_marks / max_total * 100) if max_total > 0 else 0

    return ScriptResult(
        student_id=student_id,
        subject=subject,
        questions=questions,
        total_marks=total_marks,
        max_total_marks=max_total,
        percentage=round(percentage, 2),
        grade=calculate_grade(percentage),
        processing_time_ms=0,  # Set by caller
        model_used="",  # Set by caller
    )


def calculate_grade(percentage: float) -> str:
    """Calculate grade from percentage (WAEC grading system)."""
    if percentage >= 75:
        return "A1"
    elif percentage >= 70:
        return "B2"
    elif percentage >= 65:
        return "B3"
    elif percentage >= 60:
        return "C4"
    elif percentage >= 55:
        return "C5"
    elif percentage >= 50:
        return "C6"
    elif percentage >= 45:
        return "D7"
    elif percentage >= 40:
        return "E8"
    else:
        return "F9"
