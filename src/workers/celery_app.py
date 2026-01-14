"""
Celery application for distributed task processing.

Use this for:
1. High-volume batch processing
2. Long-running marking jobs
3. Distributed processing across multiple machines

Run worker: celery -A src.workers.celery_app worker --loglevel=info --concurrency=4
Run beat (scheduler): celery -A src.workers.celery_app beat --loglevel=info
Monitor: celery -A src.workers.celery_app flower
"""

from celery import Celery
from celery.signals import worker_ready
import structlog

from ..config import get_settings

settings = get_settings()
logger = structlog.get_logger()

# Create Celery app
celery_app = Celery(
    "script_marking",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

# Celery configuration
celery_app.conf.update(
    # Task settings
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,

    # Performance optimization
    worker_prefetch_multiplier=1,  # Prevent worker from grabbing too many tasks
    task_acks_late=True,  # Ack after task completion (prevents lost tasks)
    task_reject_on_worker_lost=True,

    # Concurrency
    worker_concurrency=settings.num_marking_workers,

    # Result backend settings
    result_expires=3600,  # Results expire after 1 hour

    # Task routing - separate queues for different task types
    task_routes={
        "src.workers.celery_app.mark_single_script_task": {"queue": "marking"},
        "src.workers.celery_app.mark_batch_scripts_task": {"queue": "marking"},
        "src.workers.celery_app.ocr_extract_task": {"queue": "ocr"},
    },

    # Rate limiting
    task_annotations={
        "src.workers.celery_app.mark_single_script_task": {
            "rate_limit": "100/m",  # 100 per minute per worker
        },
    },

    # Retry settings
    task_default_retry_delay=60,  # Wait 60 seconds before retry
    task_max_retries=3,
)


@worker_ready.connect
def on_worker_ready(**kwargs):
    """Initialize resources when worker starts."""
    logger.info("Celery worker ready, initializing inference engine...")

    # Initialize inference engine in worker process
    import asyncio
    from ..inference.vllm_engine import init_vllm_engine

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        loop.run_until_complete(init_vllm_engine())
        logger.info("Inference engine initialized in worker")
    except Exception as e:
        logger.error("Failed to initialize inference engine", error=str(e))
    finally:
        loop.close()


# ============ Celery Tasks ============

@celery_app.task(bind=True, max_retries=3)
def mark_single_script_task(
    self,
    student_id: str,
    subject: str,
    guideline: dict,
    image_urls: list[str],
) -> dict:
    """
    Celery task to mark a single script.
    Use for distributed processing.
    """
    import asyncio
    from ..inference.marking_engine import mark_script

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result = loop.run_until_complete(
            mark_script(
                student_id=student_id,
                subject=subject,
                guideline=guideline,
                image_urls=image_urls,
            )
        )
        return result.model_dump()

    except Exception as e:
        logger.error("Task failed", task_id=self.request.id, error=str(e))
        # Retry with exponential backoff
        raise self.retry(exc=e, countdown=60 * (2 ** self.request.retries))

    finally:
        loop.close()


@celery_app.task(bind=True)
def mark_batch_scripts_task(
    self,
    scripts: list[dict],
    guideline: dict,
    mode: str = "balanced",
    callback_url: str | None = None,
) -> list[dict]:
    """
    Celery task to mark a batch of scripts.
    """
    import asyncio
    from ..inference.marking_engine import mark_scripts_batch
    from ..models.schemas import SingleScriptRequest

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        # Convert dicts to schema objects
        script_requests = [SingleScriptRequest(**s) for s in scripts]

        results = loop.run_until_complete(
            mark_scripts_batch(
                scripts=script_requests,
                guideline=guideline,
                mode=mode,
            )
        )

        results_dict = [r.model_dump() for r in results]

        # Send callback if provided
        if callback_url:
            loop.run_until_complete(send_callback(callback_url, results_dict))

        return results_dict

    except Exception as e:
        logger.error("Batch task failed", task_id=self.request.id, error=str(e))
        raise

    finally:
        loop.close()


@celery_app.task(bind=True)
def ocr_extract_task(
    self,
    image_urls: list[str],
) -> str:
    """
    Celery task for OCR text extraction.
    """
    import asyncio
    from .ocr_worker import ocr_processor

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        text = loop.run_until_complete(ocr_processor.process_script(image_urls))
        return text

    except Exception as e:
        logger.error("OCR task failed", task_id=self.request.id, error=str(e))
        raise self.retry(exc=e, countdown=30)

    finally:
        loop.close()


@celery_app.task
def process_examination_batch(
    exam_id: str,
    subject: str,
    guideline_id: str,
    students: list[dict],
) -> dict:
    """
    High-level task to process an entire examination batch.
    Orchestrates marking of all students' scripts.
    """
    from celery import group

    logger.info(
        "Starting examination batch",
        exam_id=exam_id,
        subject=subject,
        student_count=len(students),
    )

    # Create a group of marking tasks
    marking_tasks = group(
        mark_single_script_task.s(
            student_id=student["student_id"],
            subject=subject,
            guideline={"id": guideline_id},  # Will be resolved in task
            image_urls=student["image_urls"],
        )
        for student in students
    )

    # Execute all tasks in parallel
    result = marking_tasks.apply_async()

    # Wait for all to complete and collect results
    results = result.get()

    return {
        "exam_id": exam_id,
        "subject": subject,
        "total_students": len(students),
        "results": results,
    }


async def send_callback(url: str, results: list[dict]):
    """Send results to callback URL."""
    import httpx

    async with httpx.AsyncClient() as client:
        await client.post(url, json={"results": results}, timeout=30)


# ============ Task Chains for Complex Workflows ============

def create_marking_workflow(
    student_id: str,
    subject: str,
    guideline: dict,
    image_urls: list[str],
    use_ocr: bool = False,
):
    """
    Create a task workflow for marking with optional OCR preprocessing.
    """
    from celery import chain

    if use_ocr:
        # OCR -> Marking chain
        workflow = chain(
            ocr_extract_task.s(image_urls),
            mark_with_extracted_text.s(student_id, subject, guideline),
        )
    else:
        # Direct marking
        workflow = mark_single_script_task.s(
            student_id, subject, guideline, image_urls
        )

    return workflow


@celery_app.task
def mark_with_extracted_text(
    extracted_text: str,
    student_id: str,
    subject: str,
    guideline: dict,
) -> dict:
    """Mark using pre-extracted OCR text."""
    import asyncio
    from ..inference.marking_engine import mark_script_sync

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result = loop.run_until_complete(
            mark_script_sync(
                student_id=student_id,
                subject=subject,
                guideline_text=guideline.get("parsed_content", {}).get("raw_text", ""),
                images_base64=[],  # Already have text
                question_numbers=None,
            )
        )
        return result.model_dump()

    finally:
        loop.close()
