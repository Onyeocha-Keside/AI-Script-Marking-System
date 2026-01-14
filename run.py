#!/usr/bin/env python3
"""
Start the AI Script Marking API Server.

Usage:
    python run.py

Then open: http://localhost:8000/docs
"""

import os
import sys

# Set Python path
os.environ["PYTHONPATH"] = os.getcwd()

def main():
    # Check dependencies
    try:
        import fastapi
        import openai
        import uvicorn
        from PIL import Image
    except ImportError as e:
        print(f"Missing dependency: {e.name}")
        print("Run: pip install -r requirements.txt")
        sys.exit(1)

    # Check API key based on provider
    from dotenv import load_dotenv
    load_dotenv()

    provider = os.getenv("LLM_PROVIDER", "gemini")

    if provider == "gemini":
        if not os.getenv("GEMINI_API_KEY"):
            print("Error: GEMINI_API_KEY not set in .env")
            sys.exit(1)
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    elif provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            print("Error: OPENAI_API_KEY not set in .env")
            sys.exit(1)
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    elif provider == "vllm":
        model = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct-AWQ")
    else:
        print(f"Error: Unknown LLM_PROVIDER: {provider}")
        sys.exit(1)

    print("=" * 50)
    print("AI Script Marking System")
    print("=" * 50)
    print(f"Provider: {provider}")
    print(f"Model: {model}")
    print(f"API Docs: http://localhost:8000/docs")
    print(f"Health: http://localhost:8000/health")
    print("=" * 50)

    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )

if __name__ == "__main__":
    main()
