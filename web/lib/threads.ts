import type { Msg, ThreadSummary } from "./types.ts";

const MAX_THREADS = 20;

/** Saved chats with `msg` added to chat `id` (created if new) and that chat moved to the front.
 *
 * Builds on the chat's own saved messages, never on what is on screen: a stopped stream reports
 * after the user may have opened another chat.
 */
export function addMessage(
  threads: ThreadSummary[],
  id: string,
  msg: Msg,
  now: number
): ThreadSummary[] {
  const msgs = [...(threads.find((t) => t.id === id)?.msgs ?? []), msg];
  const firstUser = msgs.find((m) => m.role === "user")?.text ?? "Untitled inquiry";
  const title = firstUser.length > 44 ? `${firstUser.slice(0, 44)}…` : firstUser;
  const others = threads.filter((t) => t.id !== id);
  return [{ id, title, updatedAt: now, msgs }, ...others].slice(0, MAX_THREADS);
}
