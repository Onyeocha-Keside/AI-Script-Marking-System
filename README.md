# AI Script Marking System

A fast, explainable AI-powered examination script marking system that reads handwritten answers and grades them against marking schemes.

## Features

- **Vision-based marking** - Reads handwritten scripts directly from images
- **Explainable scores** - Shows which marking criteria were met/not met
- **Multiple providers** - Supports OpenAI, Google Gemini, and self-hosted vLLM
- **Parallel processing** - Mark multiple scripts simultaneously
- **Fast** - Optimized for speed (~3-4s per script, 45+ scripts/minute in batch)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

Copy `.env.example` to `.env` and add your API key:

```bash
cp .env.example .env
```

Edit `.env`:
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here
```

### 3. Run the Server

```bash
python3 run.py
```

Server starts at `http://localhost:8000`

### 4. Open API Docs

Visit `http://localhost:8000/docs` for interactive API documentation.

## API Endpoints

### Health Check
```
GET /health
```

### Upload Marking Guideline
```
POST /guidelines/upload
```
Upload a marking scheme (PDF, DOCX, or TXT).

### Mark Single Script
```
POST /mark/single
```
Mark one student's script.

**Parameters:**
- `guideline_id` - ID from uploaded guideline
- `student_id` - Student identifier
- `images` - Script image(s)

### Mark Multiple Scripts (Batch)
```
POST /mark/folder
```
Mark multiple students' scripts in parallel.

**Parameters:**
- `guideline_id` - ID from uploaded guideline
- `images` - All script images (named with student IDs)

**File Naming Convention:**
```
studentID_page1.jpg
studentID_page2.jpg
```
Images are automatically grouped by the part before the underscore.

**Example:**
- `STU001_1.jpg`, `STU001_2.jpg` → Student STU001 (2 pages)
- `STU002_1.jpg` → Student STU002 (1 page)

## Response Format

```json
{
  "student_id": "STU001",
  "questions": [
    {
      "question_number": 1,
      "awarded_marks": 8,
      "max_marks": 10,
      "criteria": [
        {"point": "Define term correctly", "marks": 2, "awarded": 2, "met": true},
        {"point": "Give 2 examples", "marks": 4, "awarded": 4, "met": true},
        {"point": "Explain significance", "marks": 2, "awarded": 2, "met": true},
        {"point": "Real-world application", "marks": 2, "awarded": 0, "met": false, "reason": "Not addressed"}
      ],
      "feedback": "Good understanding, missed application"
    }
  ],
  "total_marks": 8,
  "max_total_marks": 10,
  "percentage": 80,
  "grade": "A1",
  "overall_feedback": "Strong performance with minor gaps",
  "processing_time_ms": 3451
}
```

## Configuration

Edit `.env` to customize:

```env
# Provider: openai, gemini, or vllm
LLM_PROVIDER=openai

# OpenAI
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# Gemini (free tier available)
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-2.0-flash

# Speed settings
IMAGE_MAX_SIZE=768
IMAGE_QUALITY=60
MAX_CONCURRENT_REQUESTS=50
```

## Performance

| Mode | Speed | Throughput |
|------|-------|------------|
| Single script | ~3-4s | 15-20/min |
| Batch (parallel) | ~1.3s effective | 45+/min |

### Speed Optimizations

1. **Parallel processing** - Multiple API calls simultaneously
2. **Image compression** - 768px max, 60% JPEG quality
3. **Auto detail mode** - OpenAI picks optimal resolution
4. **Reduced tokens** - Concise prompts and responses
5. **Connection reuse** - Persistent HTTP clients

## Grading Scale (WAEC)

| Grade | Percentage |
|-------|------------|
| A1 | 75-100% |
| B2 | 70-74% |
| B3 | 65-69% |
| C4 | 60-64% |
| C5 | 55-59% |
| C6 | 50-54% |
| D7 | 45-49% |
| E8 | 40-44% |
| F9 | 0-39% |

## Project Structure

```
.
├── src/
│   ├── api/
│   │   └── main.py          # FastAPI endpoints
│   ├── inference/
│   │   └── engine.py        # LLM providers (OpenAI, Gemini, vLLM)
│   ├── config.py            # Settings management
│   └── models/
│       └── schemas.py       # Pydantic models
├── run.py                   # Entry point
├── requirements.txt
├── .env                     # Your configuration
└── .env.example             # Template
```

## Providers

### OpenAI (Recommended)
- Model: `gpt-4o-mini`
- Best balance of speed and accuracy
- Pay-per-use pricing

### Google Gemini
- Model: `gemini-2.0-flash`
- Free tier available (1,500 requests/day)
- May hit rate limits

### vLLM (Self-hosted)
- Fastest option (~0.5s per script)
- Requires GPU server
- See `GPU_RENTAL_GUIDE.md`

## License

MIT
