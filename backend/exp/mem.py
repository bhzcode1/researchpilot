import sys, threading, time, uuid
t = time.time()
def log(s):
    d = dict(l.split(":", 1) for l in open("/proc/self/status") if l.startswith(("VmRSS", "VmHWM")))
    print(f"[{time.time() - t:6.1f}s] {s:<30}", " ".join(f"{k}={int(v.split()[0]) // 1024}MB" for k, v in d.items()), flush=True)
import app.main
app.main.get_graph.__wrapped__()
import torch; print("threads", torch.get_num_threads())
from app.ingest.pipeline import ingest
def one(u):
    r = ingest(u, "mem-" + uuid.uuid4().hex[:8]); log(f"done {u[-12:]} chunks={r['chunks']}")
def many(us):
    ts = [threading.Thread(target=one, args=(u,)) for u in us]; [x.start() for x in ts]; [x.join() for x in ts]
A = "https://arxiv.org/pdf/"
{"one": lambda: one(A + "2106.09685"), "long": lambda: one(A + "2005.14165"),
 "two": lambda: many([A + "2106.09685", A + "1810.04805"]),
 "three": lambda: many([A + "2106.09685", A + "1810.04805", A + "2005.11401"])}[sys.argv[1]]()
log("FINISHED " + sys.argv[1])
