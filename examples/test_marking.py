#!/usr/bin/env python3
"""
Example: Test the marking API.

This script demonstrates how to:
1. Upload a marking guideline
2. Submit a script for marking
3. Poll for results
"""

import httpx
import base64
import time
from pathlib import Path

BASE_URL = "http://localhost:8000"


def test_health():
    """Test API health."""
    response = httpx.get(f"{BASE_URL}/health")
    print("Health check:", response.json())
    return response.status_code == 200


def upload_text_guideline():
    """Upload a sample marking guideline."""
    guideline_text = """
    MARKING SCHEME - Mathematics Paper 1

    Question 1 (10 marks)
    Solve the quadratic equation: x² + 5x + 6 = 0

    Expected answer:
    - Factorize: (x + 2)(x + 3) = 0 [3 marks]
    - x = -2 or x = -3 [3 marks]
    - Verification [2 marks]
    - Correct presentation [2 marks]

    Question 2 (15 marks)
    Find the derivative of f(x) = 3x³ + 2x² - 5x + 1

    Expected answer:
    - Apply power rule correctly [5 marks]
    - f'(x) = 9x² + 4x - 5 [5 marks]
    - Show working [5 marks]

    Question 3 (10 marks)
    Calculate the area of a triangle with base 12cm and height 8cm.

    Expected answer:
    - Formula: A = ½ × base × height [3 marks]
    - Substitution: A = ½ × 12 × 8 [3 marks]
    - Answer: A = 48 cm² [4 marks]
    """

    response = httpx.post(
        f"{BASE_URL}/guidelines/text",
        data={
            "guideline_text": guideline_text,
            "subject": "Mathematics",
            "paper_number": "Paper 1",
            "year": 2024,
            "total_marks": 35,
        },
    )

    result = response.json()
    print("Guideline uploaded:", result)
    return result["guideline_id"]


def mark_direct_with_text(guideline_id: str):
    """
    Direct marking with inline guideline and sample base64 'image'.
    In production, use actual script images.
    """
    # Simulated student answer (in production, this would be base64 encoded image)
    sample_answer = """
    Question 1:
    x² + 5x + 6 = 0
    (x + 2)(x + 3) = 0
    x = -2 or x = -3

    Question 2:
    f(x) = 3x³ + 2x² - 5x + 1
    f'(x) = 9x² + 4x - 5

    Question 3:
    Area = 1/2 * base * height
    Area = 1/2 * 12 * 8
    Area = 48 cm²
    """

    # For vision models, you'd use actual image bytes
    # Here we simulate with text for testing
    guideline_text = """
    Question 1 (10 marks): Solve x² + 5x + 6 = 0
    - Factorize correctly: 3 marks
    - Find both roots: 3 marks
    - Show working: 4 marks

    Question 2 (15 marks): Find derivative of 3x³ + 2x² - 5x + 1
    - Correct application of power rule: 10 marks
    - Final answer: 5 marks

    Question 3 (10 marks): Calculate triangle area (base=12, height=8)
    - Correct formula: 3 marks
    - Correct calculation: 4 marks
    - Correct answer with units: 3 marks
    """

    # In production with images:
    # with open("script_page1.jpg", "rb") as f:
    #     image_b64 = base64.b64encode(f.read()).decode()

    # For testing without actual images, we'll use single script endpoint
    response = httpx.post(
        f"{BASE_URL}/mark/single",
        json={
            "student_id": "WA12345678",
            "subject": "Mathematics",
            "image_urls": [],  # Would contain actual image paths/URLs
            "guideline_id": guideline_id,
            "priority": "normal",
        },
        timeout=60.0,
    )

    result = response.json()
    print("Marking task created:", result)
    return result.get("task_id")


def poll_for_results(task_id: str, max_wait: int = 120):
    """Poll for task completion."""
    print(f"Polling for task {task_id}...")

    start = time.time()
    while time.time() - start < max_wait:
        response = httpx.get(f"{BASE_URL}/tasks/{task_id}")
        result = response.json()

        print(f"Status: {result['status']} - Progress: {result['progress']*100:.0f}%")

        if result["status"] == "completed":
            print("\n✓ Marking complete!")
            return result

        if result["status"] == "failed":
            print(f"\n✗ Marking failed: {result.get('error')}")
            return result

        time.sleep(2)

    print("Timeout waiting for results")
    return None


def batch_marking_example(guideline_id: str):
    """Example of batch marking multiple scripts."""
    scripts = [
        {
            "student_id": f"WA{1000 + i}",
            "subject": "Mathematics",
            "image_urls": [f"./data/student_{i}/page1.jpg", f"./data/student_{i}/page2.jpg"],
            "guideline_id": guideline_id,
            "priority": "normal",
        }
        for i in range(5)
    ]

    response = httpx.post(
        f"{BASE_URL}/mark/batch",
        json={
            "guideline_id": guideline_id,
            "scripts": scripts,
            "processing_mode": "balanced",  # fast, balanced, or accurate
            "callback_url": None,  # Optional webhook for results
        },
        timeout=30.0,
    )

    result = response.json()
    print(f"Batch task created: {result}")
    return result.get("task_id")


def main():
    print("=" * 60)
    print("AI Script Marking System - Test Suite")
    print("=" * 60)

    # 1. Health check
    print("\n1. Checking API health...")
    if not test_health():
        print("API not available. Start with: python run.py")
        return

    # 2. Upload guideline
    print("\n2. Uploading marking guideline...")
    guideline_id = upload_text_guideline()

    # 3. Submit for marking
    print("\n3. Submitting script for marking...")
    task_id = mark_direct_with_text(guideline_id)

    if task_id:
        # 4. Poll for results
        print("\n4. Waiting for results...")
        results = poll_for_results(task_id)

        if results and results.get("results"):
            print("\n" + "=" * 60)
            print("MARKING RESULTS")
            print("=" * 60)
            for r in results["results"] if isinstance(results["results"], list) else [results["results"]]:
                print(f"\nStudent: {r.get('student_id')}")
                print(f"Total: {r.get('total_marks')}/{r.get('max_total_marks')}")
                print(f"Grade: {r.get('grade')}")
                print(f"Percentage: {r.get('percentage')}%")

    print("\n" + "=" * 60)
    print("Test complete!")


if __name__ == "__main__":
    main()
