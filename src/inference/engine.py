"""
Unified Inference Engine - Supports Gemini, OpenAI, and vLLM.

Switch between providers via LLM_PROVIDER in .env:
- "gemini" = Google Gemini (free tier, fast)
- "openai" = OpenAI API (pay per request)
- "vllm" = Your own GPU server
"""

import asyncio
import base64
import io
import time
import json
import re
from typing import Optional
import httpx
from PIL import Image
import structlog

from ..config import get_settings

settings = get_settings()
logger = structlog.get_logger()


def compress_image(image_bytes: bytes) -> str:
    """Compress image for faster upload. Returns base64 string."""
    img = Image.open(io.BytesIO(image_bytes))

    # Convert to RGB
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    # Resize if too large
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
    Mark a script using the configured provider.
    Automatically uses Gemini, OpenAI or vLLM based on settings.
    """
    if settings.llm_provider == "gemini":
        return await _mark_with_gemini(images, marking_scheme, student_id)
    elif settings.llm_provider == "openai":
        return await _mark_with_openai(images, marking_scheme, student_id)
    elif settings.llm_provider == "vllm":
        return await _mark_with_vllm(images, marking_scheme, student_id)
    else:
        raise ValueError(f"Unknown provider: {settings.llm_provider}")


async def mark_scripts_batch(
    scripts: list[dict],
    marking_scheme: str,
) -> list[dict]:
    """Mark multiple scripts in parallel."""
    tasks = [
        mark_script(
            images=script["images"],
            marking_scheme=marking_scheme,
            student_id=script.get("student_id", f"student_{i}"),
        )
        for i, script in enumerate(scripts)
    ]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    processed = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error("Marking failed", index=i, error=str(result))
            processed.append({
                "student_id": scripts[i].get("student_id", f"student_{i}"),
                "error": str(result),
                "total_marks": 0,
            })
        else:
            processed.append(result)

    return processed


# ============ Gemini Implementation ============

async def _mark_with_gemini(
    images: list[bytes],
    marking_scheme: str,
    student_id: str,
) -> dict:
    """Mark using Google Gemini API with retry logic for rate limits."""
    import google.generativeai as genai

    start_time = time.time()

    # Configure Gemini
    genai.configure(api_key=settings.gemini_api_key)
    model = genai.GenerativeModel(settings.gemini_model)

    # Compress images in parallel
    loop = asyncio.get_event_loop()
    compressed = await asyncio.gather(*[
        loop.run_in_executor(None, compress_image, img)
        for img in images
    ])

    # Build prompt
    prompt = _build_prompt(marking_scheme)

    # Prepare content with images
    content = [prompt]
    for img_b64 in compressed:
        img_bytes = base64.b64decode(img_b64)
        content.append({
            "mime_type": "image/jpeg",
            "data": img_bytes
        })

    # Call Gemini with retry for rate limits
    max_retries = 4
    response = None
    for attempt in range(max_retries):
        try:
            response = await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: model.generate_content(
                    content,
                    generation_config=genai.types.GenerationConfig(
                        temperature=0.1,
                        max_output_tokens=2000,
                    )
                )
            )
            break  # Success, exit retry loop
        except Exception as e:
            error_str = str(e).lower()
            is_rate_limit = any(x in error_str for x in ["429", "resourceexhausted", "quota", "rate limit", "retry"])
            if is_rate_limit:
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 5  # 5, 10, 15 seconds (more generous backoff)
                    logger.warning(f"Rate limited (attempt {attempt + 1}/{max_retries}), waiting {wait_time}s...")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"Rate limit exceeded after {max_retries} attempts")
                    raise
            else:
                logger.error(f"Gemini API error: {e}")
                raise

    if response is None:
        raise RuntimeError("Failed to get response from Gemini")

    result = _parse_response(response.text)
    result["student_id"] = student_id
    result["processing_time_ms"] = int((time.time() - start_time) * 1000)
    result["model"] = settings.gemini_model
    result["provider"] = "gemini"

    return result


# ============ OpenAI Implementation ============

async def _mark_with_openai(
    images: list[bytes],
    marking_scheme: str,
    student_id: str,
) -> dict:
    """Mark using OpenAI API."""
    from openai import AsyncOpenAI

    start_time = time.time()

    client = AsyncOpenAI(
        api_key=settings.openai_api_key,
        timeout=settings.request_timeout,
    )

    # Compress images in parallel
    loop = asyncio.get_event_loop()
    compressed = await asyncio.gather(*[
        loop.run_in_executor(None, compress_image, img)
        for img in images
    ])

    # Build message
    content = [{"type": "text", "text": _build_prompt(marking_scheme)}]
    for img_b64 in compressed:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}", "detail": "auto"}
        })

    response = await client.chat.completions.create(
        model=settings.openai_model,
        messages=[{"role": "user", "content": content}],
        max_tokens=settings.openai_max_tokens,
        temperature=0.1,
    )

    result = _parse_response(response.choices[0].message.content or "")
    result["student_id"] = student_id
    result["processing_time_ms"] = int((time.time() - start_time) * 1000)
    result["model"] = settings.openai_model
    result["provider"] = "openai"

    return result


# ============ vLLM Implementation ============

async def _mark_with_vllm(
    images: list[bytes],
    marking_scheme: str,
    student_id: str,
) -> dict:
    """Mark using vLLM server (running on rented GPU)."""
    start_time = time.time()

    # Compress images
    loop = asyncio.get_event_loop()
    compressed = await asyncio.gather(*[
        loop.run_in_executor(None, compress_image, img)
        for img in images
    ])

    # Build message (same format as OpenAI)
    content = [{"type": "text", "text": _build_prompt(marking_scheme)}]
    for img_b64 in compressed:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
        })

    # Call vLLM server (OpenAI-compatible endpoint)
    headers = {"Content-Type": "application/json"}
    if settings.vllm_api_key:
        headers["Authorization"] = f"Bearer {settings.vllm_api_key}"

    async with httpx.AsyncClient(timeout=settings.request_timeout) as client:
        response = await client.post(
            f"{settings.vllm_api_url}/v1/chat/completions",
            headers=headers,
            json={
                "model": settings.vllm_model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 2000,
                "temperature": 0.1,
            },
        )
        response.raise_for_status()
        data = response.json()

    result_text = data["choices"][0]["message"]["content"]
    result = _parse_response(result_text)
    result["student_id"] = student_id
    result["processing_time_ms"] = int((time.time() - start_time) * 1000)
    result["model"] = settings.vllm_model
    result["provider"] = "vllm"

    return result


# ============ Shared Helpers ============

def _build_prompt(marking_scheme: str) -> str:
    """Build the marking prompt."""
    return f"""Mark the handwritten script using this scheme:
{marking_scheme}

Return JSON only:
{{"questions":[{{"question_number":1,"awarded_marks":X,"max_marks":Y,"criteria":[{{"point":"marking point from scheme","marks":2,"awarded":2,"met":true}},{{"point":"another point","marks":2,"awarded":0,"met":false,"reason":"why not met"}}],"feedback":"brief summary"}}],"total_marks":X,"max_total_marks":Y,"overall_feedback":"brief"}}"""


def _parse_response(response_text: str) -> dict:
    """Parse JSON response from LLM."""
    try:
        json_match = re.search(r'\{[\s\S]*\}', response_text)
        if json_match:
            data = json.loads(json_match.group())
            total = data.get("total_marks", 0)
            max_total = data.get("max_total_marks", 1)
            percentage = round(total / max_total * 100, 1) if max_total else 0

            return {
                "questions": data.get("questions", []),
                "total_marks": total,
                "max_total_marks": max_total,
                "overall_feedback": data.get("overall_feedback", ""),
                "percentage": percentage,
                "grade": _calculate_grade(percentage),
            }
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning("Parse error", error=str(e))

    return {
        "questions": [],
        "total_marks": 0,
        "max_total_marks": 0,
        "overall_feedback": response_text[:500],
        "percentage": 0,
        "grade": "F9",
        "parse_error": True,
    }


def _calculate_grade(percentage: float) -> str:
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
