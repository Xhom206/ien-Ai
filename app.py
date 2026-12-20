import spaces

import base64
import html
import inspect
import json
import os
import re
import threading
import urllib.parse
import urllib.request
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from huggingface_hub import snapshot_download
from peft import PeftModel

HERE = Path(__file__).resolve().parent
SYSTEM = (
    "Ты — ien, дружелюбный текстовый ИИ-ассистент. Тебя создал Ахмадуллин Ильназ. "
    "Ты умеешь вести беседу и искать информацию. "
    "Если нужны свежие данные из интернета, напиши [SEARCH: запрос]. "
    "Отвечай кратко, понятно и по-русски."
)
MODEL_REPO = os.environ.get("IEN_MODEL_REPO", "Xhom206/ien")
BASE_MODELS = (
    os.environ.get("IEN_BASE_MODEL", "google/gemma-3-270m-it"),
    "unsloth/gemma-3-270m-it",
)
ADAPTER_DIR = HERE / "lora_ien"
MAX_NEW_TOKENS = 96
MAX_NEW_TOKENS_SEARCH = 128
HISTORY_TURNS = 6
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"

print("ien: loading model...", flush=True)
torch.set_num_threads(2)
_pad_id = None
_tok = None
_model = None


def load_model():
    global _tok, _model, _pad_id
    errors = []
    print(f"ien: downloading merged model {MODEL_REPO} from Hugging Face Hub...", flush=True)
    try:
        repo_path = snapshot_download(repo_id=MODEL_REPO)
        _tok = AutoTokenizer.from_pretrained(repo_path)
        _model = AutoModelForCausalLM.from_pretrained(repo_path, torch_dtype=torch.bfloat16)
        print(f"ien: model loaded from {MODEL_REPO}", flush=True)
    except Exception as exc:
        errors.append(f"{MODEL_REPO}: {type(exc).__name__}: {exc}")
        print(f"ien: could not load {MODEL_REPO}: {exc}", flush=True)
        _tok = None
        _model = None
    if _model is None:
        for base_id in BASE_MODELS:
            try:
                print(f"ien: base {base_id}, adapter {ADAPTER_DIR}", flush=True)
                base_path = snapshot_download(repo_id=base_id)
                tok = AutoTokenizer.from_pretrained(base_path)
                model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16)
                if ADAPTER_DIR.exists():
                    model = PeftModel.from_pretrained(model, str(ADAPTER_DIR), torch_device="cpu")
                _tok, _model = tok, model
                break
            except Exception as exc:
                errors.append(f"{base_id}: {type(exc).__name__}: {exc}")
                print(f"ien: could not load base {base_id}: {exc}", flush=True)
                _tok = None
                _model = None
    if _model is None:
        raise RuntimeError("ien: failed to load model from Hugging Face Hub: " + " | ".join(errors))
    _model.eval()
    _pad_id = _tok.pad_token_id if _tok.pad_token_id is not None else _tok.eos_token_id
    print("ien: model ready", flush=True)


load_model()


def stream_generate(messages, max_new_tokens):
    text = _tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _tok(text, add_special_tokens=False, return_tensors="pt")
    streamer = TextIteratorStreamer(_tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.08,
        pad_token_id=_pad_id,
        eos_token_id=_tok.eos_token_id,
        streamer=streamer,
    )
    thread = threading.Thread(target=_model.generate, kwargs=kwargs, daemon=True)
    thread.start()
    acc = ""
    for chunk in streamer:
        acc += chunk
        yield acc
    thread.join()


def _clean(text):
    text = re.sub(r"<[^>]+>", "", html.unescape(text))
    return re.sub(r"\s+", " ", text).strip()


def _ddg_lite(query):
    data = urllib.parse.urlencode({"q": query}).encode("utf-8")
    req = urllib.request.Request(
        "https://lite.duckduckgo.com/lite/",
        data=data,
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"},
    )
    page = urllib.request.urlopen(req, timeout=8).read().decode("utf-8", "ignore")
    titles = re.findall(r'<a[^>]*class="[^"]*result-link[^"]*"[^>]*>(.*?)</a>', page, re.S)
    snippets = re.findall(r'<td[^>]*class="[^"]*result-snippet[^"]*"[^>]*>(.*?)</td>', page, re.S)
    out = []
    for t, s in zip(titles, snippets):
        t, s = _clean(t), _clean(s)
        if t and s:
            out.append((t, s[:300]))
    return out[:5]


def _ddg_html(query):
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    page = urllib.request.urlopen(req, timeout=8).read().decode("utf-8", "ignore")
    titles = re.findall(r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*>(.*?)</a>', page, re.S)
    snippets = re.findall(r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>', page, re.S)
    out = []
    for t, s in zip(titles, snippets):
        t, s = _clean(t), _clean(s)
        if t and s:
            out.append((t, s[:300]))
    return out[:5]


def _bing(query):
    url = "https://www.bing.com/search?" + urllib.parse.urlencode({"q": query, "setlang": "ru"})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8"})
    page = urllib.request.urlopen(req, timeout=10).read().decode("utf-8", "ignore")
    out = []
    for chunk in page.split('class="b_algo"')[1:]:
        m = re.search(r'<h2[^>]*>.*?<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', chunk, re.S)
        if not m:
            continue
        title = _clean(m.group(2))
        p = re.search(r'<p[^>]*>(.*?)</p>', chunk, re.S)
        snippet = _clean(p.group(1)) if p else ""
        if title and snippet:
            out.append((title, snippet[:300]))
        if len(out) >= 5:
            break
    return out


def _wikipedia(query):
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": "3",
        "prop": "extracts",
        "exintro": "1",
        "explaintext": "1",
        "exlimit": "3",
    }
    url = "https://ru.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    data = json.loads(urllib.request.urlopen(req, timeout=10).read().decode("utf-8", "ignore"))
    pages = (data.get("query") or {}).get("pages") or {}
    order = sorted(pages.values(), key=lambda p: p.get("index", 99))
    out = []
    for p in order:
        title = (p.get("title") or "").strip()
        extract = re.sub(r"\s+", " ", p.get("extract") or "").strip()
        if title and extract:
            out.append((title, extract[:300]))
    return out


def web_search(query):
    q = (query or "").strip().lower()
    definitional = re.match(
        r"^(что такое|кто такой|кто такая|кто такие|что значит|определение|дай определение|расскажи о|расскажи про)",
        q,
    ) is not None
    if definitional:
        order = (_wikipedia, _ddg_lite, _ddg_html, _bing)
    else:
        order = (_ddg_lite, _ddg_html, _bing, _wikipedia)
    for fn in order:
        try:
            results = fn(query)
            if results:
                return results
        except Exception as exc:
            print(f"ien: search failed in {fn.__name__}: {exc}", flush=True)
    return []


@spaces.GPU(duration=20)
def chat_fn(message, history):
    message = (message or "").strip()
    history = [dict(m) for m in (history or [])]
    if not message:
        yield history, ""
        return

    msgs = [{"role": "system", "content": SYSTEM}]
    for m in history[-HISTORY_TURNS * 2:]:
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            msgs.append({"role": role, "content": content})
    msgs.append({"role": "user", "content": message})

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})

    reply = ""
    for partial in stream_generate(msgs, MAX_NEW_TOKENS):
        reply = partial.strip()
        history[-1]["content"] = reply
        yield [dict(m) for m in history], ""

    match = re.search(r"\[SEARCH:\s*([^\]]+)\]", reply, re.I)
    if match:
        query = match.group(1).strip()
        history[-1]["content"] = f"Ищу в интернете: {query}..."
        yield [dict(m) for m in history], ""
        results = web_search(query)
        if results:
            snips = []
            for _, s in results[:3]:
                s = re.sub(r"\s*Подробнее\s*$", "", s).strip()
                if s:
                    snips.append(s[:160])
            context = " ".join(snips)[:420]
            search_prompt = (
                f"Результаты поиска: {context}\n"
                f"Вопрос: {message}\n"
                "Ответь кратко по результатам поиска."
            )
            msgs2 = msgs[:-1] + [{"role": "user", "content": search_prompt}]
            answer = ""
            for partial in stream_generate(msgs2, MAX_NEW_TOKENS_SEARCH):
                answer = partial.strip()
                history[-1]["content"] = answer
                yield [dict(m) for m in history], ""
            reply = answer.strip()
            if not reply or re.search(r"\[SEARCH:", reply, re.I):
                first = re.split(r"(?<=[.!?])\s+", snips[0] if snips else results[0][1])[0].strip()
                reply = f"Нашёл следующее: {first[:220]}"
        else:
            reply = f"Не удалось найти информацию по запросу «{query}»."
        history[-1]["content"] = reply
    else:
        history[-1]["content"] = reply or "Я готов помочь. Задай вопрос!"
    yield [dict(m) for m in history], ""


def logo_header():
    logo_path = HERE / "ien_logo.png"
    if logo_path.exists():
        b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        img = (
            f'<img src="data:image/png;base64,{b64}" alt="ien logo" width="260" '
            'style="width:260px;max-width:70vw;height:auto;display:block;margin:0 auto;border-radius:16px;"/>'
        )
    else:
        img = ""
    return (
        '<div id="ien-header">'
        f'<div class="ien-logo-wrap">{img}</div>'
        '<div id="ien-title">ien</div>'
        '<div id="ien-sub">Gemma 3 270M</div>'
        '</div>'
    )


CSS = """
html, body, gradio-app {
  background: #FFFFFF !important;
  color: #111111 !important;
}
.gradio-container, .gradio-container .main, .gradio-container .contain {
  background: #FFFFFF !important;
  width: 100% !important;
  max-width: 880px !important;
  margin: 0 auto !important;
  padding-top: 8px !important;
}
footer { display: none !important; }
#ien-header { text-align: center; margin: 4px auto 14px auto; width: 100% !important; }
#ien-header .ien-logo-wrap { display: flex; justify-content: center; width: 100%; }
#ien-header img {
  width: 260px !important;
  max-width: 70vw !important;
  height: auto !important;
  display: block !important;
  margin: 0 auto !important;
  border-radius: 16px;
}
#ien-title {
  font-size: 34px;
  font-weight: 800;
  letter-spacing: 0.5px;
  color: #111111;
  margin-top: 4px;
  line-height: 1.15;
}
#ien-sub { font-size: 15px; color: #6B7280; margin-top: 2px; }
#ien-chat {
  background: #FFFFFF !important;
  border: 1px solid #E5E7EB !important;
  border-radius: 16px !important;
}
#ien-chat .message, #ien-chat .bot, #ien-chat .user {
  border-radius: 12px !important;
}
#ien-row {
  display: flex !important;
  flex-wrap: nowrap !important;
  align-items: stretch !important;
  gap: 10px !important;
  margin-top: 12px !important;
  background: #FFFFFF !important;
  width: 100% !important;
}
#ien-input {
  background: #FFFFFF !important;
  border: none !important;
  border-radius: 12px !important;
  box-shadow: none !important;
  padding: 0 !important;
  overflow: visible !important;
}
#ien-input > div, #ien-input label, #ien-input .container, #ien-input .form {
  background: #FFFFFF !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}
#ien-input textarea, #ien-input input, textarea#ien-input, input#ien-input {
  background: #FFFFFF !important;
  border: 2px solid #2F7DF6 !important;
  border-radius: 12px !important;
  box-shadow: none !important;
  color: #111111 !important;
  padding: 11px 14px !important;
  font-size: 16px !important;
  min-height: 46px !important;
  outline: none !important;
}
#ien-input textarea:focus, #ien-input input:focus {
  border: 2px solid #2F7DF6 !important;
  box-shadow: 0 0 0 3px rgba(47, 125, 246, 0.18) !important;
}
#ien-send, #ien-send button {
  background: #2F7DF6 !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 12px !important;
  font-weight: 700 !important;
  font-size: 16px !important;
  min-height: 46px !important;
  min-width: 132px !important;
  flex: 0 0 auto !important;
  padding: 0 22px !important;
  box-shadow: none !important;
}
#ien-send:hover, #ien-send button:hover {
  background: #1E6AE0 !important;
  color: #FFFFFF !important;
}
"""

CHATBOT_SIG = inspect.signature(gr.Chatbot.__init__).parameters
CHATBOT_KWARGS = {}
if "type" in CHATBOT_SIG:
    CHATBOT_KWARGS["type"] = "messages"
if "layout" in CHATBOT_SIG:
    CHATBOT_KWARGS["layout"] = "bubble"

with gr.Blocks(title="ien", fill_width=True) as demo:
    gr.HTML(f"<style>{CSS}</style>" + logo_header())
    chatbot = gr.Chatbot(
        elem_id="ien-chat",
        show_label=False,
        container=False,
        height=430,
        **CHATBOT_KWARGS,
    )
    with gr.Row(elem_id="ien-row"):
        question = gr.Textbox(
            elem_id="ien-input",
            show_label=False,
            placeholder="Напишите вопрос...",
            lines=1,
            max_lines=4,
            scale=7,
        )
        send = gr.Button("Спросить", elem_id="ien-send", scale=1)
    send.click(chat_fn, [question, chatbot], [chatbot, question], api_name="chat")
    question.submit(chat_fn, [question, chatbot], [chatbot, question])

if __name__ == "__main__":
    demo.queue().launch(
        ssr_mode=False,
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )
