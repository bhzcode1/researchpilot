// node --test lib/ (Node 23+ runs .ts directly)
import assert from "node:assert/strict";
import { test } from "node:test";
import { parseSSE } from "./sse.ts";

test("splits complete events and keeps the partial tail", () => {
  const [events, rest] = parseSSE(
    'event: run\ndata: {"run_id": "r1"}\n\nevent: token\r\ndata: {"text": "a b"}\r\n\r\nevent: do',
  );
  assert.deepEqual(events, [
    { event: "run", data: { run_id: "r1" } },
    { event: "token", data: { text: "a b" } },
  ]);
  assert.equal(rest, "event: do");
});

test("an event split across reads parses once complete", () => {
  let [events, rest] = parseSSE('event: done\ndata: {"report":');
  assert.equal(events.length, 0);
  [events, rest] = parseSSE(rest + ' null}\n\n');
  assert.deepEqual(events, [{ event: "done", data: { report: null } }]);
  assert.equal(rest, "");
});
