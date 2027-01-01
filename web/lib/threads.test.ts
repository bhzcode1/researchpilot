import assert from "node:assert/strict";
import { test } from "node:test";
import { addMessage } from "./threads.ts";
import type { Msg } from "./types.ts";

const msg = (role: Msg["role"], text: string): Msg => ({ id: text, role, text, timestamp: 0 });

test("a note for a chat the user has left keeps that chat's history", () => {
  let threads = addMessage([], "old", msg("user", "What is RAG?"), 1);
  threads = addMessage(threads, "old", msg("assistant", "Retrieval-augmented generation."), 2);
  threads = addMessage(threads, "other", msg("user", "Hi"), 3);

  // New chat was clicked mid-answer, so the stream's "stopped" note arrives for the old chat
  threads = addMessage(threads, "old", msg("assistant", "Streaming stopped by user."), 4);

  const old = threads.find((t) => t.id === "old");
  assert.equal(old?.title, "What is RAG?");
  assert.deepEqual(
    old?.msgs.map((m) => m.text),
    ["What is RAG?", "Retrieval-augmented generation.", "Streaming stopped by user."],
  );
  assert.deepEqual(threads.find((t) => t.id === "other")?.msgs.map((m) => m.text), ["Hi"]);
});

test("the latest chat comes first, long titles are cut and only 20 chats are kept", () => {
  let threads = addMessage([], "t0", msg("user", "x".repeat(50)), 0);
  assert.equal(threads[0].title, `${"x".repeat(44)}…`);
  for (let i = 1; i <= 20; i++) threads = addMessage(threads, `t${i}`, msg("user", "q"), i);
  assert.equal(threads.length, 20);
  assert.equal(threads[0].id, "t20");
  assert.ok(!threads.some((t) => t.id === "t0"));
});
