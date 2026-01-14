# GPU Rental Guide for vLLM

This guide explains how to rent a GPU server and run vLLM for cheaper, faster script marking.

## When to Use vLLM vs OpenAI

| Scenario | Recommendation |
|----------|----------------|
| Testing / Development | Use OpenAI (simpler) |
| < 500 scripts | Use OpenAI |
| 500 - 5,000 scripts | Either works |
| > 5,000 scripts | Use vLLM (much cheaper) |
| Need fastest speed | Use vLLM |

## Cost Comparison

```
100,000 WAEC Scripts:

OpenAI (gpt-4o-mini):
  ~$0.015 per script × 100,000 = $1,500

vLLM on Rented GPU:
  RTX 4090: ~$0.50/hr × 50 hrs = $25
  A10G:     ~$1.00/hr × 40 hrs = $40

Savings: ~$1,450+
```

---

## GPU Rental Sites (Recommended)

### 1. RunPod (Easiest for Beginners)
- **Website**: https://runpod.io
- **Best GPUs**: RTX 4090 ($0.44/hr), A10G ($0.79/hr), A100 ($1.89/hr)
- **Pros**: Easy setup, templates available, good UI
- **Payment**: Credit card, crypto

**How to fund:**
1. Go to https://runpod.io
2. Create account
3. Click "Add Credits" → Add $10-50 to start
4. Use credit card or crypto

### 2. Lambda Labs (Best for Professionals)
- **Website**: https://lambdalabs.com/cloud
- **Best GPUs**: A10 ($0.75/hr), A100 ($1.29/hr), H100 ($2.49/hr)
- **Pros**: Reliable, good documentation
- **Payment**: Credit card

### 3. Vast.ai (Cheapest)
- **Website**: https://vast.ai
- **Best GPUs**: RTX 4090 ($0.30/hr), A100 ($1.50/hr)
- **Pros**: Cheapest prices, marketplace model
- **Cons**: Less reliable, community GPUs
- **Payment**: Credit card, crypto

### 4. Together.ai (Serverless Option)
- **Website**: https://together.ai
- **Pros**: No server management, pay per token
- **Pricing**: ~$0.20 per 1M tokens

---

## Step-by-Step: RunPod Setup

### Step 1: Create Account & Add Funds
1. Go to https://runpod.io
2. Sign up with email
3. Go to "Billing" → "Add Credits"
4. Add $10-20 to start (enough for testing)

### Step 2: Deploy GPU Pod
1. Click "Deploy" → "GPU Pods"
2. Select GPU:
   - **Budget**: RTX 4090 24GB (~$0.44/hr)
   - **Performance**: A10G 24GB (~$0.79/hr)
   - **Best**: A100 40GB (~$1.89/hr)
3. Select template: "RunPod Pytorch 2.1"
4. Set disk size: 50GB
5. Click "Deploy"

### Step 3: Install vLLM on the Pod
Once pod is running, click "Connect" → "Terminal" and run:

```bash
# Install vLLM
pip install vllm

# Start vLLM server with vision model
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-VL-7B-Instruct-AWQ \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 4096 \
    --trust-remote-code
```

### Step 4: Get Your Server URL
1. In RunPod, go to your pod
2. Find "Connect" → Note the public IP
3. Your URL is: `http://<POD_IP>:8000`

### Step 5: Update Your .env
```env
LLM_PROVIDER=vllm
VLLM_API_URL=http://your-pod-ip:8000
VLLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct-AWQ
```

### Step 6: Test It
```bash
# Test the vLLM server
curl http://your-pod-ip:8000/health

# Run your marking system
python run.py
```

---

## Quick Commands for vLLM Server

### Start vLLM (on rented GPU)
```bash
# For RTX 4090 / A10G (24GB VRAM)
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-VL-7B-Instruct-AWQ \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 4096

# For A100 40GB (can run larger model)
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-VL-72B-Instruct-AWQ \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 1
```

### Check if Server is Running
```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
```

---

## Recommended GPU for Your Budget

| Budget | GPU | Scripts/Hour | Monthly Cost (8hr/day) |
|--------|-----|--------------|------------------------|
| Low | RTX 4090 | ~2,000 | ~$100 |
| Medium | A10G | ~3,000 | ~$200 |
| High | A100 40GB | ~5,000 | ~$450 |

---

## Troubleshooting

### "Connection refused"
- Make sure vLLM server is running
- Check if port 8000 is exposed in RunPod settings

### "Out of memory"
- Use quantized model (AWQ): `Qwen2.5-VL-7B-Instruct-AWQ`
- Reduce `--max-model-len` to 2048

### "Model not found"
- First run downloads the model (~15GB)
- Wait 5-10 minutes for download

---

## Summary

1. **Start with OpenAI** (current setup works)
2. **When ready to scale**: Rent GPU from RunPod ($10-20 to test)
3. **For production**: Use A10G or RTX 4090 (~$0.50-1/hr)
4. **Savings**: 50-100x cheaper than OpenAI at scale
