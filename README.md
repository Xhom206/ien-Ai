---
title: ien
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.25.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: ien — текстовый ИИ на базе Gemma 3 270M
---

# ien

Текстовый ИИ-ассистент **ien** на базе Gemma 3 270M Instruct, дообученный через LoRA для дружелюбной беседы на русском языке и поиска информации.

Создатель: **Ахмадуллин Ильназ**.

## Файлы для загрузки в Space

- `app.py` — интерфейс Gradio и логика чата
- `requirements.txt` — зависимости (transformers, peft, accelerate, safetensors)
- `ien_logo.png` — логотип (вверху по центру)
- `lora_ien/adapter_config.json`, `lora_ien/adapter_model.safetensors` — LoRA-адаптер модели ien
- `README.md` — этот файл

Модель загружается как базовая `unsloth/gemma-3-270m-it` (открытая копия Gemma 3 270M Instruct на Hugging Face) плюс адаптер `lora_ien`.
