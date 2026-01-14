"""
Pydantic schemas for API request/response models.
"""

from pydantic import BaseModel, Field
from typing import Optional, Literal
from datetime import datetime
from enum import Enum


class TaskStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class QuestionType(str, Enum):
    OBJECTIVE = "objective"  # Multiple choice, fill in blanks
    THEORY = "theory"  # Essay, short answer
    PRACTICAL = "practical"  # Calculations, diagrams


# ============ Request Models ============

class MarkingGuidelineUpload(BaseModel):
    """Schema for uploading marking guidelines."""
    subject: str = Field(..., description="Subject name (e.g., 'Mathematics', 'English')")
    paper_number: str = Field(..., description="Paper number (e.g., 'Paper 1', 'Paper 2')")
    year: int = Field(..., description="Examination year")
    total_marks: int = Field(..., description="Total marks for the paper")


class SingleScriptRequest(BaseModel):
    """Request to mark a single student script."""
    student_id: str = Field(..., description="Student WAEC number")
    subject: str = Field(..., description="Subject being marked")
    image_urls: list[str] = Field(..., description="URLs or paths to script images")
    guideline_id: str = Field(..., description="ID of the marking guideline to use")
    priority: Literal["low", "normal", "high"] = "normal"


class BatchMarkingRequest(BaseModel):
    """Request to mark multiple scripts in batch."""
    guideline_id: str = Field(..., description="Marking guideline ID")
    scripts: list[SingleScriptRequest] = Field(..., description="List of scripts to mark")
    callback_url: Optional[str] = Field(None, description="URL to POST results when complete")
    processing_mode: Literal["fast", "balanced", "accurate"] = "balanced"


class DirectMarkingRequest(BaseModel):
    """Direct marking request with inline guideline and images (base64)."""
    student_id: str
    subject: str
    guideline_text: str = Field(..., description="Plain text marking scheme")
    images_base64: list[str] = Field(..., description="Base64 encoded images")
    question_numbers: Optional[list[int]] = Field(None, description="Specific questions to mark")


# ============ Response Models ============

class QuestionResult(BaseModel):
    """Result for a single question."""
    question_number: int
    max_marks: int
    awarded_marks: float
    feedback: str
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence 0-1")
    extracted_text: Optional[str] = Field(None, description="OCR extracted answer text")


class ScriptResult(BaseModel):
    """Complete marking result for a student script."""
    student_id: str
    subject: str
    questions: list[QuestionResult]
    total_marks: float
    max_total_marks: int
    percentage: float
    grade: Optional[str] = None
    processing_time_ms: int
    model_used: str


class TaskResponse(BaseModel):
    """Response when a marking task is created."""
    task_id: str
    status: TaskStatus
    message: str
    estimated_completion_seconds: Optional[int] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class TaskStatusResponse(BaseModel):
    """Response for task status query."""
    task_id: str
    status: TaskStatus
    progress: float = Field(..., ge=0.0, le=1.0, description="Progress 0-1")
    scripts_completed: int
    scripts_total: int
    results: Optional[list[ScriptResult]] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: Literal["healthy", "degraded", "unhealthy"]
    version: str
    llm_provider: str
    ocr_enabled: bool
    gpu_available: bool
    active_tasks: int
    queue_size: int


class GuidelineResponse(BaseModel):
    """Response after uploading a marking guideline."""
    guideline_id: str
    subject: str
    paper_number: str
    year: int
    total_marks: int
    questions_parsed: int
    cached: bool
    message: str
