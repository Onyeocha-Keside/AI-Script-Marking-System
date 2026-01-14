"""
Configuration for AI Script Marking System.
Supports both OpenAI API and vLLM (remote GPU server).
"""

from pydantic_settings import BaseSettings
from typing import Literal
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings."""

    # API Settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Provider Selection: "gemini" or "openai" or "vllm"
    # - gemini: Google Gemini (free tier available, fast)
    # - openai: Uses OpenAI API (pay per request)
    # - vllm: Uses your own GPU server
    llm_provider: Literal["gemini", "openai", "vllm"] = "gemini"

    # ============ Gemini Settings ============
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"  # Latest flash model with vision

    # ============ OpenAI Settings ============
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_max_tokens: int = 1500

    # ============ vLLM Settings (Remote GPU Server) ============
    # This is the URL of your vLLM server running on a rented GPU
    # Example: "http://your-runpod-ip:8000" or "http://localhost:8000"
    vllm_api_url: str = "http://localhost:8000"
    vllm_model: str = "Qwen/Qwen2.5-VL-7B-Instruct-AWQ"  # Quantized, fits 16GB GPU
    vllm_api_key: str = ""  # Optional, if you set one on vLLM server

    # ============ Speed Settings ============
    max_concurrent_requests: int = 50
    image_max_size: int = 768   # Resize images (pixels) - smaller = faster
    image_quality: int = 60     # JPEG quality (lower = faster upload)
    request_timeout: int = 120  # seconds

    # ============ Batch Processing ============
    batch_size: int = 10

    # Logging
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Cost comparison (approximate)
COST_COMPARISON = """
╔══════════════════════════════════════════════════════════════════╗
║                    COST COMPARISON                                ║
╠══════════════════════════════════════════════════════════════════╣
║  Volume          │ OpenAI (gpt-4o-mini) │ vLLM (Rented GPU)      ║
║──────────────────┼──────────────────────┼────────────────────────║
║  100 scripts     │ ~$1.50               │ ~$0.50 (1 hr rental)   ║
║  1,000 scripts   │ ~$15                 │ ~$1.00 (2 hrs)         ║
║  10,000 scripts  │ ~$150                │ ~$5.00 (10 hrs)        ║
║  100,000 scripts │ ~$1,500              │ ~$25 (50 hrs)          ║
╠══════════════════════════════════════════════════════════════════╣
║  Recommendation:                                                  ║
║  - Under 500 scripts/day → Use OpenAI (simpler)                  ║
║  - Over 500 scripts/day → Use vLLM (much cheaper)                ║
╚══════════════════════════════════════════════════════════════════╝
"""
