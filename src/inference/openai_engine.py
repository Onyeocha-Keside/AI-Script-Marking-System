"""
OpenAI Inference Engine - Optimized for maximum speed.

Speed optimizations:
1. Async/concurrent API calls
2. Image compression before upload
3. Connection pooling
4. Parallel batch processing
"""

import asyncio
import base64
import io
import time
from typing import Optional
from openai import AsyncOpenAI
from PIL import Image
import structlog

from ..config import get_settings

settings = get_settings()
logger = structlog.get_logger()

# Global client with connection pooling
_client: Optional[AsyncOpenAI] = None


def get_client() -> AsyncOpenAI:
    """Get or create OpenAI client with connection reuse."""
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            timeout=settings.request_timeout,
            max_retries=2,
        )
    return _client


def compress_image(image_bytes: bytes) -> str:
    """
    Compress image for faster upload.
    Returns base64 encoded string.
    """
    img = Image.open(io.BytesIO(image_bytes))

    # Convert to RGB if needed
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    # Resize if too large (key speed optimization)
    max_size = settings.image_max_size
    if max(img.size) > max_size:
        ratio = max_size / max(img.size)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    # Compress to JPEG
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=settings.image_quality, optimize=True)

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


async def mark_script(
    images: list[bytes],
    marking_scheme: str,
    student_id: str = "",
) -> dict:
    """
    Mark a single script using OpenAI Vision.

    Args:
        images: List of image bytes (script pages)
        marking_scheme: The marking guidelines text
        student_id: Optional student identifier

    Returns:
        Marking result dict
    """
    start_time = time.time()
    client = get_client()

    # Compress images in parallel (CPU-bound, use thread pool)
    loop = asyncio.get_event_loop()
    compressed_images = await asyncio.gather(*[
        loop.run_in_executor(None, compress_image, img)
        for img in images
    ])

    # Build message content
    content = [
        {
            "type": "text",
            "text": f"""You are an expert examination script marker. Mark the student's answers according to the marking scheme below.

MARKING SCHEME:
{marking_scheme}

OUTPUT FORMAT (JSON only, no other text):
{{
    "questions": [
        {{"question_number": 1, "awarded_marks": X, "max_marks": Y, "feedback": "brief feedback", "confidence": 0.X}},
        ...
    ],
    "total_marks": X,
    "max_total_marks": Y,
    "overall_feedback": "brief overall comment"
}}

Now mark the student's script shown in the image(s):"""
        }
    ]

    # Add images
    for img_b64 in compressed_images:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{img_b64}",
                "detail": "high"  # Use "low" for even faster processing
            }
        })

    # Call OpenAI
    response = await client.chat.completions.create(
        model=settings.openai_model,
        messages=[{"role": "user", "content": content}],
        max_tokens=settings.openai_max_tokens,
        temperature=0.1,  # Low for consistent marking
    )

    result_text = response.choices[0].message.content or ""
    processing_time = int((time.time() - start_time) * 1000)

    # Parse response
    result = parse_marking_response(result_text)
    result["student_id"] = student_id
    result["processing_time_ms"] = processing_time
    result["model"] = settings.openai_model

    logger.info(
        "Script marked",
        student_id=student_id,
        time_ms=processing_time,
        total_marks=result.get("total_marks"),
    )

    return result


async def mark_scripts_batch(
    scripts: list[dict],
    marking_scheme: str,
) -> list[dict]:
    """
    Mark multiple scripts in parallel for maximum speed.

    Args:
        scripts: List of {"student_id": str, "images": list[bytes]}
        marking_scheme: Shared marking guidelines

    Returns:
        List of marking results
    """
    start_time = time.time()

    # Create tasks for all scripts
    tasks = [
        mark_script(
            images=script["images"],
            marking_scheme=marking_scheme,
            student_id=script.get("student_id", f"student_{i}"),
        )
        for i, script in enumerate(scripts)
    ]

    # Run all in parallel (OpenAI handles rate limiting)
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Handle any errors
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error("Marking failed", index=i, error=str(result))
            processed_results.append({
                "student_id": scripts[i].get("student_id", f"student_{i}"),
                "error": str(result),
                "total_marks": 0,
            })
        else:
            processed_results.append(result)

    total_time = int((time.time() - start_time) * 1000)
    logger.info(
        "Batch complete",
        scripts=len(scripts),
        total_time_ms=total_time,
        avg_time_ms=total_time // len(scripts) if scripts else 0,
    )

    return processed_results


def parse_marking_response(response_text: str) -> dict:
    """Parse the JSON response from OpenAI."""
    import json
    import re

    try:
        # Extract JSON from response
        json_match = re.search(r'\{[\s\S]*\}', response_text)
        if json_match:
            data = json.loads(json_match.group())
            return {
                "questions": data.get("questions", []),
                "total_marks": data.get("total_marks", 0),
                "max_total_marks": data.get("max_total_marks", 0),
                "overall_feedback": data.get("overall_feedback", ""),
                "percentage": round(
                    data.get("total_marks", 0) / data.get("max_total_marks", 1) * 100, 1
                ) if data.get("max_total_marks") else 0,
                "grade": calculate_grade(
                    data.get("total_marks", 0) / data.get("max_total_marks", 1) * 100
                    if data.get("max_total_marks") else 0
                ),
            }
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning("Parse error", error=str(e))

    return {
        "questions": [],
        "total_marks": 0,
        "max_total_marks": 0,
        "overall_feedback": response_text[:500],
        "parse_error": True,
    }


def calculate_grade(percentage: float) -> str:
    """WAEC grading system."""
    if percentage >= 75: return "A1"
    if percentage >= 70: return "B2"
    if percentage >= 65: return "B3"
    if percentage >= 60: return "C4"
    if percentage >= 55: return "C5"
    if percentage >= 50: return "C6"
    if percentage >= 45: return "D7"
    if percentage >= 40: return "E8"
    return "F9"
