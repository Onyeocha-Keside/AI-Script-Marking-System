"""
OCR Worker - High-performance text extraction from exam script images.

Supports multiple OCR backends:
1. PaddleOCR - Best for handwriting recognition
2. EasyOCR - Good balance of speed/accuracy
3. Tesseract - Lightweight, good for printed text

Optimizations:
- Batch processing for multiple images
- GPU acceleration
- Image preprocessing pipeline
- Async processing
"""

import asyncio
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
import io
import structlog

from ..config import get_settings

settings = get_settings()
logger = structlog.get_logger()

# Thread pool for CPU-bound OCR operations
_executor = ThreadPoolExecutor(max_workers=settings.num_ocr_workers)

# Global OCR engine instance
_ocr_engine = None


def get_ocr_engine():
    """Get or initialize the OCR engine based on configuration."""
    global _ocr_engine

    if _ocr_engine is not None:
        return _ocr_engine

    if settings.ocr_engine == "paddleocr":
        _ocr_engine = init_paddleocr()
    elif settings.ocr_engine == "easyocr":
        _ocr_engine = init_easyocr()
    elif settings.ocr_engine == "tesseract":
        _ocr_engine = init_tesseract()
    else:
        raise ValueError(f"Unknown OCR engine: {settings.ocr_engine}")

    return _ocr_engine


def init_paddleocr():
    """Initialize PaddleOCR - best for handwritten text."""
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(
        use_angle_cls=True,  # Detect text angle
        lang="en",
        use_gpu=settings.ocr_use_gpu,
        show_log=False,
        # Optimization settings
        enable_mkldnn=True,  # Intel MKL-DNN acceleration
        cpu_threads=settings.num_ocr_workers,
        # Model selection for handwriting
        rec_model_dir=None,  # Use default, or specify handwriting model
        det_model_dir=None,
        cls_model_dir=None,
    )

    logger.info("PaddleOCR initialized", use_gpu=settings.ocr_use_gpu)
    return {"engine": "paddleocr", "ocr": ocr}


def init_easyocr():
    """Initialize EasyOCR - good balance of speed and accuracy."""
    import easyocr

    reader = easyocr.Reader(
        settings.ocr_languages,
        gpu=settings.ocr_use_gpu,
        model_storage_directory="./models/easyocr",
        download_enabled=True,
    )

    logger.info("EasyOCR initialized", languages=settings.ocr_languages)
    return {"engine": "easyocr", "reader": reader}


def init_tesseract():
    """Initialize Tesseract OCR - lightweight option."""
    import pytesseract

    # Verify tesseract is installed
    try:
        pytesseract.get_tesseract_version()
    except Exception:
        raise RuntimeError("Tesseract not installed. Run: brew install tesseract")

    logger.info("Tesseract OCR initialized")
    return {"engine": "tesseract"}


async def extract_text_from_images(images: list[bytes]) -> str:
    """
    Extract text from multiple images.

    Args:
        images: List of image bytes

    Returns:
        Combined extracted text from all images
    """
    loop = asyncio.get_event_loop()

    # Process images in parallel using thread pool
    tasks = [
        loop.run_in_executor(_executor, extract_text_single, img, i)
        for i, img in enumerate(images)
    ]

    results = await asyncio.gather(*tasks)

    # Combine results with page markers
    combined_text = ""
    for i, text in enumerate(results):
        combined_text += f"\n--- Page {i + 1} ---\n{text}\n"

    return combined_text.strip()


def extract_text_single(image_bytes: bytes, page_num: int = 0) -> str:
    """
    Extract text from a single image (synchronous, runs in thread pool).
    """
    from PIL import Image

    ocr_data = get_ocr_engine()
    engine = ocr_data["engine"]

    # Load image
    img = Image.open(io.BytesIO(image_bytes))

    # Preprocess image for better OCR
    img = preprocess_for_ocr(img)

    if engine == "paddleocr":
        return extract_with_paddleocr(ocr_data["ocr"], img)
    elif engine == "easyocr":
        return extract_with_easyocr(ocr_data["reader"], img)
    elif engine == "tesseract":
        return extract_with_tesseract(img)
    else:
        raise ValueError(f"Unknown engine: {engine}")


def preprocess_for_ocr(img) -> "Image":
    """
    Preprocess image for optimal OCR accuracy.
    """
    from PIL import Image, ImageEnhance, ImageFilter
    import numpy as np

    # Convert to RGB if needed
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize if too small (OCR works better with larger images)
    min_dimension = 1000
    if min(img.size) < min_dimension:
        ratio = min_dimension / min(img.size)
        new_size = (int(img.width * ratio), int(img.height * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    # Enhance contrast
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)

    # Sharpen
    img = img.filter(ImageFilter.SHARPEN)

    # Convert to grayscale for OCR
    img = img.convert("L")

    # Binarization (adaptive thresholding)
    img_array = np.array(img)

    # Simple adaptive thresholding
    threshold = np.mean(img_array)
    img_array = ((img_array > threshold) * 255).astype(np.uint8)

    img = Image.fromarray(img_array)

    return img


def extract_with_paddleocr(ocr, img) -> str:
    """Extract text using PaddleOCR."""
    import numpy as np

    # Convert PIL image to numpy array
    img_array = np.array(img)

    # Run OCR
    result = ocr.ocr(img_array, cls=True)

    if not result or not result[0]:
        return ""

    # Extract text with position ordering
    lines = []
    for line in result[0]:
        if line and len(line) >= 2:
            text = line[1][0]  # Text content
            confidence = line[1][1]  # Confidence score
            if confidence > 0.5:  # Filter low-confidence results
                lines.append(text)

    return "\n".join(lines)


def extract_with_easyocr(reader, img) -> str:
    """Extract text using EasyOCR."""
    import numpy as np

    img_array = np.array(img)

    # Run OCR
    results = reader.readtext(
        img_array,
        detail=1,
        paragraph=True,  # Group text into paragraphs
        min_size=10,
        text_threshold=0.7,
        low_text=0.4,
    )

    # Extract text
    lines = []
    for bbox, text, confidence in results:
        if confidence > 0.5:
            lines.append(text)

    return "\n".join(lines)


def extract_with_tesseract(img) -> str:
    """Extract text using Tesseract OCR."""
    import pytesseract

    # Configure Tesseract for handwriting
    config = (
        "--oem 3 "  # LSTM neural net mode
        "--psm 6 "  # Assume uniform block of text
        "-c preserve_interword_spaces=1"
    )

    text = pytesseract.image_to_string(img, config=config)

    return text.strip()


async def extract_text_batch(images_batch: list[list[bytes]]) -> list[str]:
    """
    Extract text from multiple scripts (each script has multiple page images).

    Args:
        images_batch: List of scripts, each containing list of page images

    Returns:
        List of extracted text for each script
    """
    tasks = [extract_text_from_images(images) for images in images_batch]
    return await asyncio.gather(*tasks)


class OCRProcessor:
    """
    High-level OCR processor with caching and batch optimization.
    """

    def __init__(self):
        self.cache = {}  # Simple cache for repeated images

    async def process_script(
        self,
        image_urls: list[str],
        use_cache: bool = True,
    ) -> str:
        """Process a complete script and return extracted text."""
        from ..inference.marking_engine import load_images

        # Load images
        images = await load_images(image_urls)

        # Check cache
        if use_cache:
            cache_key = hash(tuple(img[:100] for img in images))  # Hash first 100 bytes
            if cache_key in self.cache:
                logger.debug("OCR cache hit", cache_key=cache_key)
                return self.cache[cache_key]

        # Extract text
        text = await extract_text_from_images(images)

        # Cache result
        if use_cache:
            self.cache[cache_key] = text

        return text

    async def process_batch(
        self,
        scripts_images: list[list[str]],
    ) -> list[str]:
        """Process multiple scripts in parallel."""
        tasks = [self.process_script(urls) for urls in scripts_images]
        return await asyncio.gather(*tasks)

    def clear_cache(self):
        """Clear the OCR cache."""
        self.cache.clear()


# Global OCR processor instance
ocr_processor = OCRProcessor()
