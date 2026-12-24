// The one connection to Hush on this computer: a live stream of what it is doing (/api/events) and a few
// requests (/api/...). Same origin, JSON only (hush/ui/server.py refuses anything else).
import { useEffect, useState } from "react";

export type Status = "loading" | "error" | "idle" | "listening" | "reading" | "done" | "paused";
export type Face = "ok" | "none" | "far" | "turned" | null;

export interface Live {
  phase: "loading" | "ready" | "error";
  status: Status;
  face: Face;
  level: number[];
  message: { id: number; text: string; tone: "info" | "problem" } | null;
}

/** One word of the last sentence, as Hush lined its guesses up (hush/wordnet.py). */
export interface Word {
  /** Which word it is, for `history/word`. */
  slot: number;
  /** As the sentence has it; "_" where Hush thinks a word may be missing. */
  text: string;
  /** Hush doubts this word. */
  flag: boolean;
  /** You changed it: it is no longer Hush's first guess. */
  changed: boolean;
  /** What it can be swapped for, best first; "" takes the word out. */
  alts: string[];
}

export interface Sentence {
  id: string;
  time: number;
  text: string;
  alts: string[];
  unsure: boolean;
  copied: boolean;
  fixed?: boolean;
  /** alts were read again after a word was fixed: they are worth showing. */
  again?: boolean;
  canTeach: boolean;
  /** Only on the last sentence typed: its words can be fixed one by one. */
  words?: Word[];
}

export interface Training {
  open: boolean;
  clips: number;
  goal: number;
  canTrain: boolean;
  running: boolean;
  progress: string;
  prompt: string | null;
  pack: string | null;
  lastRead: { prompt: string; heard: string; wrong: number; words: number } | null;
  sessionClips: number;
  accuracy: number | null;
  paused: boolean;
  report: {
    clips?: number;
    heldout?: number;
    original_wer?: number;
    current_wer?: number;
    new_wer?: number;
    installed?: boolean;
    time?: string;
  } | null;
}

export interface State extends Live {
  error: string | null;
  settings: { handsfree: boolean; copy: boolean; learn: boolean; key: string; video: boolean };
  history: Sentence[];
  stats: { words: number; wordsToday: number; sentences: number };
  vocab: { word: string; learned: boolean }[];
  training: Training;
  model: { personal: boolean; voting: boolean };
}

type Listener = (s: State) => void;
let current: State | null = null;
const listeners = new Set<Listener>();

function publish(next: State) {
  current = next;
  listeners.forEach((l) => l(next));
}

let started = false;
function connect() {
  if (started) return;
  started = true;
  const open = () => {
    const events = new EventSource(document.documentElement.dataset.bar ? "./api/events?who=bar" : "./api/events");
    events.addEventListener("state", (e) => publish(JSON.parse((e as MessageEvent).data) as State));
    events.addEventListener("live", (e) => {
      if (current) publish({ ...current, ...(JSON.parse((e as MessageEvent).data) as Live) });
    });
    events.onerror = () => {
      events.close();
      publish({ ...(current ?? ({} as State)), phase: "error", error: "Can’t reach Hush. Is it still running?" } as State);
      setTimeout(open, 1500);
    };
  };
  open();
}

/** Everything Hush is doing, live. Null until the first answer. */
export function useHush(): State | null {
  const [state, setState] = useState(current);
  useEffect(() => {
    connect();
    listeners.add(setState);
    return () => void listeners.delete(setState);
  }, []);
  return state;
}

export interface Reply extends State {
  added?: string[];
  sentences?: number;
}

/** Ask Hush to do something. Resolves with the new state, or throws the words to show. */
export async function act(path: string, body: Record<string, unknown> = {}): Promise<Reply> {
  const res = await fetch(`./api/${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const reply = (await res.json()) as Reply;
  publish(reply);
  if (!res.ok) throw new Error(reply.error ?? "Couldn’t do that. Try again.");
  return reply;
}

/** Hush types into the app you're writing in. While this window is in front it copies instead, so it needs to know. */
export function reportFocus() {
  const send = () => void act("focus", { focused: document.hasFocus() }).catch(() => undefined);
  window.addEventListener("focus", send);
  window.addEventListener("blur", send);
  send();
}

export async function copyText(text: string) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}
