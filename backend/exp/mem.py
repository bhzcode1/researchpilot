"""Peak memory of adding one PDF, in the real image. Env: EMB_BATCH, TORCH_THREADS (empty = today)."""
import os, time, uuid

def stat():
    d = dict(l.split(":", 1) for l in open("/proc/self/status") if l.startswith(("VmRSS", "VmHWM")))
    return " ".join(f"{k}={int(v.split()[0]) // 1024}MB" for k, v in d.items())

t = time.time()
def log(s): print(f"[{time.time() - t:6.1f}s] {s:<22} {stat()}", flush=True)

log("start")
import app.main
from app.ingest import embed
from app.ingest.loaders import load
from app.ingest.splitters import split_by
log("app imported")
app.main.get_graph.__wrapped__()
log("graph built")
import torch
if os.environ.get("TORCH_THREADS"): torch.set_num_threads(int(os.environ["TORCH_THREADS"]))
print("torch threads", torch.get_num_threads(), flush=True)
if os.environ.get("EMB_BATCH"):
    real = embed.init_embeddings
    embed.init_embeddings = lambda m: real(m, encode_kwargs={"batch_size": int(os.environ["EMB_BATCH"])})
e = embed.get_embeddings(); e.embed_query("warm")
log("model loaded")
url = "https://arxiv.org/pdf/2106.09685"
print("chunks", len(split_by(load(url))), flush=True); log("pdf parsed")
from app.ingest.pipeline import ingest
print(ingest(url, "mem-" + uuid.uuid4().hex[:8]), flush=True)
log("INGESTED")
