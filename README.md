Here's the English translation:

# ien — Text AI on Gemma 3 270M

**ien** — a lightweight text AI built on **Gemma 3 270M Instruct + LoRA**. It can hold conversations, answer questions, and search for information via `[SEARCH: query]`.

**🌐 Web version (Hugging Face Space):** https://huggingface.co/spaces/Xhom206/ien-ai

> Runs on ZeroGPU (free quota: 5 minutes of GPU per day).

## Features

- Dialogue in Russian and English
- Answer to the question "who created you?" → "Akhmadullin Ilnaz"
- Information search: if the response contains `[SEARCH: query]`, the app searches DuckDuckGo / Wikipedia and appends the results to the answer
- Gradio interface: centered logo, white background, blue input field outline

## Repository contents

| File | Description |
|---|---|
| `app.py` | Gradio app for the Hugging Face Space |
| `requirements.txt` | Dependencies (`transformers`, `peft`, `accelerate`, `safetensors`) |
| `lora_ien/` | LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`) |
| `ien_logo.png` | ien logo |
| `README.md` | This file |

## Model

- **Base:** `unsloth/gemma-3-270m-it` (an open copy of Gemma 3 270M Instruct)
- **Adapter:** LoRA, rank 8, alpha 16
- **Training:** 126 dialogue examples (creator, conversation, search)
- **Loss:** 3.95 → 0.812 (140 steps on CPU)

## Running locally

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860.

> For local use, you can run the merged model in `ien/` (if available), or `unsloth/gemma-3-270m-it` + `lora_ien/`.

## Hugging Face Space

The `ien-ai` Space uses Gradio + ZeroGPU:

- `import spaces` — first line of `app.py`
- `@spaces.GPU(duration=20)` on the generation function
- `requirements.txt` without `spaces`, `torch`, `gradio` (the platform installs its own versions)
- `README.md` with a YAML header (`sdk: gradio`, `app_file: app.py`, `sdk_version: 5.25.0`)

## Limitations

- 270M parameters — the model is very small; its actual knowledge is limited
- Search only works when `[SEARCH: ...]` appears in the response
- The web version on ZeroGPU has a daily quota

## Links

- Web version: https://huggingface.co/spaces/Xhom206/ien-ai
- GitHub (AVX CODE — terminal version): https://github.com/Xhom206/AVX-Codeai
