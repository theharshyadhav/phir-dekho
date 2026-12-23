"""Serve Patram 1.5 from its open weights without Docker, in the same request format as its vLLM server.

  export HF_TOKEN=...      (accept the access conditions on the model page first)
  python serve_patram.py --load bf16      one 20 GB+ GPU, or split over two 16 GB GPUs
  python serve_patram.py --load 4bit      one 16 GB GPU (needs bitsandbytes; report this in the results)
"""
import argparse
import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def load(model_id, how):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    tok = os.environ.get("HF_TOKEN")
    kw = dict(trust_remote_code=True, token=tok)
    proc = AutoProcessor.from_pretrained(model_id, **kw)
    if how == "bf16":
        kw.update(torch_dtype=torch.bfloat16, device_map="auto" if torch.cuda.device_count() > 1 else "cuda:0")
    else:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_8bit=True) if how == "8bit" else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        kw.update(quantization_config=q, device_map="auto")
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kw).eval()
    dev = model.get_input_embeddings().weight.device

    def answer(image, text, max_new):
        # the same steps as Patram's own examples/hf_examples.py
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        s = proc.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        x = proc(text=s, images=[image], return_tensors="pt").to(dev)
        with torch.inference_mode():
            y = model.generate(**x, max_new_tokens=max_new, do_sample=False)
        return proc.post_process_image_text_to_text(y[:, x["input_ids"].shape[1]:])[0].strip()
    return answer


def handler(answer):
    from PIL import Image
    lock, stats = threading.Lock(), dict(calls=0, seconds=0.0)

    class H(BaseHTTPRequestHandler):
        def send(self, o, code=200):
            b = json.dumps(o).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)

        def do_GET(self):
            self.send(dict(data=[dict(id="patram")], stats=stats))

        def do_POST(self):
            try:
                b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                c = b["messages"][-1]["content"]
                url = next(p["image_url"]["url"] for p in c if p["type"] == "image_url")
                im = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
                with lock:
                    t = time.time(); out = answer(im, next(p["text"] for p in c if p["type"] == "text"), b.get("max_tokens", 600))
                    stats["calls"] += 1; stats["seconds"] = round(stats["seconds"] + time.time() - t, 2)
                self.send(dict(choices=[dict(index=0, message=dict(role="assistant", content=out))]))
            except Exception as e:
                import traceback; traceback.print_exc()
                self.send(dict(error=repr(e)), 500)

        def log_message(self, *a): pass
    return H


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="bharatgenai/Patram1.5-7B"); a.add_argument("--load", choices=["bf16", "8bit", "4bit"], default="bf16")
    a.add_argument("--port", type=int, default=8000)
    o = a.parse_args()
    f = load(o.model, o.load)
    print("Application startup complete", flush=True)
    ThreadingHTTPServer(("127.0.0.1", o.port), handler(f)).serve_forever()
