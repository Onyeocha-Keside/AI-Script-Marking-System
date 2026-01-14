"""
vLLM-based inference engine for high-throughput script marking.

Key optimizations:
1. Continuous batching - dynamically batch requests for max GPU utilization
2. PagedAttention - efficient memory management for long contexts
3. Prefix caching - cache common prefixes (marking guidelines) across requests
4. Quantization - AWQ/GPTQ for faster inference with minimal accuracy loss
"""

import asyncio
import base64
from typing import Optional, Any
import structlog

from ..config import get_settings

settings = get_settings()
logger = structlog.get_logger()

# Global engine instance
_vllm_engine: Optional[Any] = None
_vllm_tokenizer: Optional[Any] = None


async def init_vllm_engine():
    """
    Initialize vLLM engine with optimized settings.
    Call this once at application startup.
    """
    global _vllm_engine, _vllm_tokenizer

    if settings.llm_provider != "vllm_local":
        logger.info("vLLM not configured as provider, skipping initialization")
        return

    try:
        from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams
        from vllm.multimodal import MultiModalDataDict

        engine_args = AsyncEngineArgs(
            model=settings.vllm_model,
            tensor_parallel_size=settings.vllm_tensor_parallel_size,
            gpu_memory_utilization=settings.vllm_gpu_memory_utilization,
            max_model_len=settings.vllm_max_model_len,
            quantization=settings.vllm_quantization,
            enable_prefix_caching=settings.vllm_enable_prefix_caching,
            # Additional optimizations
            trust_remote_code=True,
            dtype="auto",  # auto-detect best dtype
            enforce_eager=False,  # Use CUDA graphs for speed
            max_num_batched_tokens=32768,  # Allow large batches
            max_num_seqs=settings.max_concurrent_requests,
        )

        _vllm_engine = AsyncLLMEngine.from_engine_args(engine_args)

        logger.info(
            "vLLM engine initialized",
            model=settings.vllm_model,
            tensor_parallel=settings.vllm_tensor_parallel_size,
            quantization=settings.vllm_quantization,
        )

    except ImportError:
        logger.warning("vLLM not installed, falling back to API-based inference")
    except Exception as e:
        logger.error("Failed to initialize vLLM engine", error=str(e))
        raise


async def generate_vllm(
    prompt: str,
    images: Optional[list[bytes]] = None,
    max_tokens: int = 2000,
    temperature: float = 0.1,
    request_id: Optional[str] = None,
) -> str:
    """
    Generate response using vLLM engine.

    Args:
        prompt: The text prompt
        images: Optional list of image bytes for vision models
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature (lower = more deterministic)
        request_id: Optional request ID for tracking

    Returns:
        Generated text response
    """
    global _vllm_engine

    if _vllm_engine is None:
        raise RuntimeError("vLLM engine not initialized")

    from vllm import SamplingParams

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=0.95,
        stop=["</answer>", "---END---"],  # Stop tokens for structured output
    )

    # Prepare multimodal data if images provided
    multi_modal_data = None
    if images:
        from vllm.multimodal import MultiModalDataDict
        # For Qwen2-VL and similar models
        multi_modal_data = {
            "image": [img for img in images],
        }

    # Generate with async streaming
    request_id = request_id or f"req_{id(prompt)}"
    full_response = ""

    async for output in _vllm_engine.generate(
        prompt,
        sampling_params,
        request_id=request_id,
        multi_modal_data=multi_modal_data,
    ):
        # Get the latest generated text
        if output.outputs:
            full_response = output.outputs[0].text

    return full_response


async def generate_batch_vllm(
    prompts: list[str],
    images_list: Optional[list[list[bytes]]] = None,
    max_tokens: int = 2000,
    temperature: float = 0.1,
) -> list[str]:
    """
    Generate responses for multiple prompts in a batch.
    vLLM handles batching efficiently via continuous batching.

    Args:
        prompts: List of prompts to process
        images_list: Optional list of image lists (one per prompt)
        max_tokens: Max tokens per response
        temperature: Sampling temperature

    Returns:
        List of generated responses
    """
    if _vllm_engine is None:
        raise RuntimeError("vLLM engine not initialized")

    # Create tasks for all prompts (vLLM will batch them internally)
    tasks = []
    for i, prompt in enumerate(prompts):
        images = images_list[i] if images_list and i < len(images_list) else None
        task = generate_vllm(
            prompt=prompt,
            images=images,
            max_tokens=max_tokens,
            temperature=temperature,
            request_id=f"batch_{i}",
        )
        tasks.append(task)

    # Run all concurrently - vLLM's continuous batching handles the rest
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Handle any exceptions
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error("Batch item failed", index=i, error=str(result))
            processed_results.append(f"ERROR: {str(result)}")
        else:
            processed_results.append(result)

    return processed_results


class InferenceEngine:
    """
    Unified inference engine supporting multiple backends.
    Automatically selects the best backend based on configuration.
    """

    def __init__(self):
        self.provider = settings.llm_provider
        self._openai_client = None
        self._httpx_client = None

    async def generate(
        self,
        prompt: str,
        images: Optional[list[bytes]] = None,
        max_tokens: int = 2000,
        temperature: float = 0.1,
    ) -> str:
        """Generate response using configured provider."""

        if self.provider == "mock":
            return await self._generate_mock(prompt, images)

        elif self.provider == "vllm_local":
            return await generate_vllm(prompt, images, max_tokens, temperature)

        elif self.provider == "openai":
            return await self._generate_openai(prompt, images, max_tokens, temperature)

        elif self.provider == "groq":
            return await self._generate_groq(prompt, images, max_tokens, temperature)

        elif self.provider == "together":
            return await self._generate_together(prompt, images, max_tokens, temperature)

        elif self.provider == "qwen_api":
            return await self._generate_qwen_api(prompt, images, max_tokens, temperature)

        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    async def _generate_mock(
        self,
        prompt: str,
        images: Optional[list[bytes]] = None,
    ) -> str:
        """
        Mock provider for testing without API keys.
        Returns realistic simulated marking responses.
        """
        import random
        import asyncio

        # Simulate processing time
        await asyncio.sleep(0.5)

        # Generate mock marking response
        num_questions = random.randint(3, 6)
        questions = []

        for i in range(1, num_questions + 1):
            max_marks = random.choice([5, 10, 15, 20])
            awarded = round(random.uniform(max_marks * 0.4, max_marks), 1)
            questions.append({
                "question_number": i,
                "awarded_marks": awarded,
                "max_marks": max_marks,
                "feedback": f"Good attempt on question {i}. Some key points were covered.",
                "confidence": round(random.uniform(0.75, 0.95), 2)
            })

        import json
        return json.dumps({
            "transcribed_answer": "[Mock OCR] Student answer text extracted from image...",
            "questions": questions,
            "reading_confidence": 0.92
        })

    async def generate_batch(
        self,
        prompts: list[str],
        images_list: Optional[list[list[bytes]]] = None,
        max_tokens: int = 2000,
        temperature: float = 0.1,
    ) -> list[str]:
        """Generate responses for multiple prompts."""

        if self.provider == "vllm_local":
            return await generate_batch_vllm(prompts, images_list, max_tokens, temperature)

        # For API-based providers, use concurrent requests
        tasks = []
        for i, prompt in enumerate(prompts):
            images = images_list[i] if images_list and i < len(images_list) else None
            task = self.generate(prompt, images, max_tokens, temperature)
            tasks.append(task)

        return await asyncio.gather(*tasks, return_exceptions=False)

    async def _generate_openai(
        self,
        prompt: str,
        images: Optional[list[bytes]],
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Generate using OpenAI API (supports GPT-4o vision)."""
        from openai import AsyncOpenAI

        if self._openai_client is None:
            self._openai_client = AsyncOpenAI(api_key=settings.openai_api_key)

        messages = []

        # Build content with text and images
        content = [{"type": "text", "text": prompt}]

        if images:
            for img in images:
                b64_img = base64.b64encode(img).decode("utf-8")
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64_img}",
                        "detail": "high",  # high detail for script reading
                    },
                })

        messages.append({"role": "user", "content": content})

        response = await self._openai_client.chat.completions.create(
            model=settings.openai_model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        return response.choices[0].message.content or ""

    async def _generate_groq(
        self,
        prompt: str,
        images: Optional[list[bytes]],
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Generate using Groq API (extremely fast inference)."""
        import httpx

        if self._httpx_client is None:
            self._httpx_client = httpx.AsyncClient(timeout=60.0)

        content = [{"type": "text", "text": prompt}]

        if images:
            for img in images:
                b64_img = base64.b64encode(img).decode("utf-8")
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64_img}",
                    },
                })

        response = await self._httpx_client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.groq_model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    async def _generate_together(
        self,
        prompt: str,
        images: Optional[list[bytes]],
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Generate using Together AI API."""
        import httpx

        if self._httpx_client is None:
            self._httpx_client = httpx.AsyncClient(timeout=60.0)

        content = [{"type": "text", "text": prompt}]

        if images:
            for img in images:
                b64_img = base64.b64encode(img).decode("utf-8")
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64_img}",
                    },
                })

        response = await self._httpx_client.post(
            "https://api.together.xyz/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.together_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.together_model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    async def _generate_qwen_api(
        self,
        prompt: str,
        images: Optional[list[bytes]],
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Generate using Alibaba's Qwen API (DashScope)."""
        import httpx

        if self._httpx_client is None:
            self._httpx_client = httpx.AsyncClient(timeout=60.0)

        content = [{"text": prompt}]

        if images:
            for img in images:
                b64_img = base64.b64encode(img).decode("utf-8")
                content.insert(0, {"image": f"data:image/jpeg;base64,{b64_img}"})

        response = await self._httpx_client.post(
            f"{settings.qwen_api_base}/services/aigc/multimodal-generation/generation",
            headers={
                "Authorization": f"Bearer {settings.qwen_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.qwen_model,
                "input": {
                    "messages": [{"role": "user", "content": content}],
                },
                "parameters": {
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
            },
        )

        response.raise_for_status()
        return response.json()["output"]["choices"][0]["message"]["content"]


# Global inference engine instance
inference_engine = InferenceEngine()
