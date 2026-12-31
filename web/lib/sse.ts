// POST + text/event-stream reader: EventSource can only GET, and /chat and /approve take a body.

export type SSEvent = { event: string; data: any };

/** Complete events in `buf`, plus the unfinished tail to keep for the next read. */
export function parseSSE(buf: string): [SSEvent[], string] {
  const blocks = buf.replace(/\r\n/g, "\n").split("\n\n");
  const rest = blocks.pop() ?? "";
  const events = blocks.filter(Boolean).map((block) => {
    let event = "message";
    let data = "";
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data += line.slice(5).trim();
    }
    return { event, data: data ? JSON.parse(data) : null };
  });
  return [events, rest];
}

export async function* streamPost(
  url: string,
  body: unknown,
  signal?: AbortSignal,
  headers: Record<string, string> = {}
): AsyncGenerator<SSEvent> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) throw new Error(await errorText(res));
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    const [events, rest] = parseSSE(buf + value);
    buf = rest;
    yield* events;
  }
}

/** FastAPI's {"detail": ...} message, or the raw body. */
export async function errorText(res: Response): Promise<string> {
  const text = await res.text();
  try {
    const detail = JSON.parse(text).detail;
    return typeof detail === "string" ? detail : JSON.stringify(detail);
  } catch {
    return text || `HTTP ${res.status}`;
  }
}
