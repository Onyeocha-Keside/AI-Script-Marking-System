"""
FastAPI Application - AI Script Marking System
Simplified API with focus on speed.
"""

import asyncio
import uuid
import io
import os
import time
from datetime import datetime, timezone
from typing import Optional
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import structlog

from ..config import get_settings
from ..inference.engine import mark_script, mark_scripts_batch

settings = get_settings()
logger = structlog.get_logger()

# Storage
guidelines_cache: dict[str, dict] = {}
tasks_store: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting AI Script Marking System", model=settings.openai_model)
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="AI Script Marking System",
    description="Fast AI-powered examination script marking",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ Response Models ============

class MarkingResult(BaseModel):
    student_id: str
    questions: list[dict]
    total_marks: float
    max_total_marks: float
    percentage: float
    grade: str
    overall_feedback: str = ""
    processing_time_ms: int
    model: str
    provider: str
    # Timing breakdown
    timing: dict = {}


class TaskStatus(BaseModel):
    task_id: str
    status: str
    progress: float = 0
    completed: int = 0
    total: int = 0
    results: Optional[list[dict]] = None
    error: Optional[str] = None


# ============ Endpoints ============

@app.get("/health")
async def health():
    """Health check."""
    if settings.llm_provider == "gemini":
        model = settings.gemini_model
    elif settings.llm_provider == "openai":
        model = settings.openai_model
    else:
        model = settings.vllm_model

    return {
        "status": "healthy",
        "provider": settings.llm_provider,
        "model": model,
    }


@app.post("/guidelines/upload")
async def upload_guideline(
    file: UploadFile = File(..., description="Marking guideline document (PDF, DOCX, or TXT)")
):
    """
    Upload a marking guideline document.
    Just upload the file - nothing else needed.
    """
    guideline_id = str(uuid.uuid4())
    content = await file.read()
    filename = file.filename or "document.txt"

    # Parse document based on type
    text = ""
    try:
        if filename.lower().endswith(".pdf"):
            from PyPDF2 import PdfReader
            reader = PdfReader(io.BytesIO(content))
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif filename.lower().endswith((".docx", ".doc")):
            from docx import Document
            doc = Document(io.BytesIO(content))
            text = "\n".join(p.text for p in doc.paragraphs)
        else:
            text = content.decode("utf-8", errors="ignore")
    except Exception as e:
        raise HTTPException(400, f"Failed to parse document: {str(e)}")

    if not text.strip():
        raise HTTPException(400, "Document appears to be empty")

    guidelines_cache[guideline_id] = {
        "id": guideline_id,
        "filename": filename,
        "text": text,
        "created_at": datetime.now(timezone.utc),
    }

    logger.info("Guideline uploaded", guideline_id=guideline_id, filename=filename)

    return {
        "guideline_id": guideline_id,
        "filename": filename,
        "characters": len(text),
        "message": "Guideline uploaded successfully",
    }


@app.get("/guidelines/{guideline_id}")
async def get_guideline(guideline_id: str):
    """Get a previously uploaded guideline."""
    if guideline_id not in guidelines_cache:
        raise HTTPException(404, "Guideline not found")

    g = guidelines_cache[guideline_id]
    return {
        "guideline_id": g["id"],
        "filename": g["filename"],
        "text_preview": g["text"][:500] + "..." if len(g["text"]) > 500 else g["text"],
        "characters": len(g["text"]),
    }


@app.get("/guidelines")
async def list_guidelines():
    """List all uploaded guidelines."""
    return [
        {
            "guideline_id": g["id"],
            "filename": g["filename"],
            "characters": len(g["text"]),
        }
        for g in guidelines_cache.values()
    ]


@app.post("/mark/single", response_model=MarkingResult)
async def mark_single(
    guideline_id: str = Form(..., description="ID of the uploaded guideline"),
    student_id: str = Form(..., description="Student identifier (e.g., WAEC number)"),
    images: list[UploadFile] = File(..., description="Script page images"),
):
    """
    Mark a single student's script.
    Upload the script images and get instant results.
    Returns detailed timing breakdown.
    """
    start_total = time.time()
    timing = {}

    if guideline_id not in guidelines_cache:
        raise HTTPException(404, "Guideline not found. Upload one first via /guidelines/upload")

    guideline = guidelines_cache[guideline_id]

    # Read all images
    start_read = time.time()
    image_bytes = await asyncio.gather(*[img.read() for img in images])
    timing["image_read_ms"] = int((time.time() - start_read) * 1000)

    # Mark the script
    start_mark = time.time()
    result = await mark_script(
        images=image_bytes,
        marking_scheme=guideline["text"],
        student_id=student_id,
    )
    timing["ai_marking_ms"] = int((time.time() - start_mark) * 1000)
    timing["total_ms"] = int((time.time() - start_total) * 1000)

    return MarkingResult(
        student_id=result.get("student_id", student_id),
        questions=result.get("questions", []),
        total_marks=result.get("total_marks", 0),
        max_total_marks=result.get("max_total_marks", 0),
        percentage=result.get("percentage", 0),
        grade=result.get("grade", ""),
        overall_feedback=result.get("overall_feedback", ""),
        processing_time_ms=result.get("processing_time_ms", 0),
        model=result.get("model", ""),
        provider=result.get("provider", settings.llm_provider),
        timing=timing,
    )


@app.post("/mark/folder")
async def mark_folder(
    guideline_id: str = Form(..., description="ID of the uploaded guideline"),
    images: list[UploadFile] = File(..., description="Upload all script images. Name files as: studentID_page1.jpg, studentID_page2.jpg, etc."),
):
    """
    Mark multiple student scripts by uploading images.

    File naming convention:
    - studentID_page1.jpg, studentID_page2.jpg (multiple pages per student)
    - OR just studentID.jpg (single page per student)

    Images are grouped by the part before the underscore (or full filename if no underscore).

    Example: STU001_1.jpg, STU001_2.jpg, STU002_1.jpg → 2 students (STU001 with 2 pages, STU002 with 1 page)
    """
    start_total = time.time()

    if guideline_id not in guidelines_cache:
        raise HTTPException(404, "Guideline not found")

    guideline = guidelines_cache[guideline_id]

    if not images:
        raise HTTPException(400, "No images uploaded")

    # Group images by student ID (extracted from filename)
    from collections import defaultdict
    student_images = defaultdict(list)

    for img in images:
        filename = img.filename or "unknown"
        # Extract student ID: part before underscore, or filename without extension
        name_without_ext = filename.rsplit(".", 1)[0]
        if "_" in name_without_ext:
            student_id = name_without_ext.split("_")[0]
        else:
            student_id = name_without_ext
        student_images[student_id].append(img)

    # Sort images within each student group by filename
    for student_id in student_images:
        student_images[student_id].sort(key=lambda x: x.filename or "")

    # Read all images first
    scripts_data = []
    for student_id, imgs in sorted(student_images.items()):
        image_bytes = [await img.read() for img in imgs]
        scripts_data.append({
            "student_id": student_id,
            "image_bytes": image_bytes,
            "pages": len(imgs),
        })

    # Mark all scripts IN PARALLEL
    async def mark_one(script_data):
        start = time.time()
        result = await mark_script(
            images=script_data["image_bytes"],
            marking_scheme=guideline["text"],
            student_id=script_data["student_id"],
        )
        result["script_time_ms"] = int((time.time() - start) * 1000)
        result["pages"] = script_data["pages"]
        return result

    results = await asyncio.gather(*[mark_one(s) for s in scripts_data])

    total_time_ms = int((time.time() - start_total) * 1000)
    avg_time_ms = total_time_ms // len(results) if results else 0

    return {
        "total_scripts": len(results),
        "total_time_ms": total_time_ms,
        "average_time_per_script_ms": avg_time_ms,
        "scripts_per_minute": round(60000 / avg_time_ms, 1) if avg_time_ms > 0 else 0,
        "results": results,
    }


@app.post("/mark/batch")
async def mark_batch(
    guideline_id: str = Form(..., description="ID of the uploaded guideline"),
    student_ids: str = Form(..., description="Comma-separated student IDs (e.g., 'STU001,STU002,STU003')"),
    images: list[UploadFile] = File(..., description="All script images in order"),
    images_per_student: int = Form(1, description="Number of pages per student"),
    background_tasks: BackgroundTasks = None,
):
    """
    Mark multiple scripts in batch.

    Upload all images in order. For example:
    - 3 students with 2 pages each = 6 images
    - Images should be ordered: [student1_page1, student1_page2, student2_page1, ...]
    """
    if guideline_id not in guidelines_cache:
        raise HTTPException(404, "Guideline not found")

    guideline = guidelines_cache[guideline_id]
    student_list = [s.strip() for s in student_ids.split(",")]

    # Validate
    expected = len(student_list) * images_per_student
    if len(images) != expected:
        raise HTTPException(
            400,
            f"Expected {expected} images ({len(student_list)} students × {images_per_student} pages), got {len(images)}"
        )

    # Read all images
    all_bytes = await asyncio.gather(*[img.read() for img in images])

    # Group by student
    scripts = []
    for i, student_id in enumerate(student_list):
        start = i * images_per_student
        end = start + images_per_student
        scripts.append({
            "student_id": student_id,
            "images": all_bytes[start:end],
        })

    # Create task
    task_id = str(uuid.uuid4())
    tasks_store[task_id] = {
        "status": "processing",
        "total": len(scripts),
        "completed": 0,
        "results": [],
        "error": None,
    }

    # Process in background
    background_tasks.add_task(
        _process_batch,
        task_id,
        scripts,
        guideline["text"],
    )

    return {
        "task_id": task_id,
        "status": "processing",
        "total_scripts": len(scripts),
        "message": f"Processing {len(scripts)} scripts. Check /tasks/{task_id} for status.",
    }


async def _process_batch(task_id: str, scripts: list[dict], marking_scheme: str):
    """Background batch processing."""
    try:
        results = await mark_scripts_batch(scripts, marking_scheme)
        tasks_store[task_id]["status"] = "completed"
        tasks_store[task_id]["results"] = results
        tasks_store[task_id]["completed"] = len(results)
        logger.info("Batch completed", task_id=task_id, count=len(results))
    except Exception as e:
        logger.error("Batch failed", task_id=task_id, error=str(e))
        tasks_store[task_id]["status"] = "failed"
        tasks_store[task_id]["error"] = str(e)


@app.get("/tasks/{task_id}", response_model=TaskStatus)
async def get_task(task_id: str):
    """Check the status of a batch marking task."""
    if task_id not in tasks_store:
        raise HTTPException(404, "Task not found")

    task = tasks_store[task_id]
    return TaskStatus(
        task_id=task_id,
        status=task["status"],
        progress=task["completed"] / task["total"] if task["total"] > 0 else 0,
        completed=task["completed"],
        total=task["total"],
        results=task.get("results") if task["status"] == "completed" else None,
        error=task.get("error"),
    )


# ============ Run ============

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)
