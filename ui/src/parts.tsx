// Small pieces every screen shares: what Hush is doing, in a word, and the camera.
import { StatusLabel, type StatusTone } from "@sam/design-system";

import type { Face, State, Status } from "./api";

const STATUS: Record<Status, { tone: StatusTone; word: string }> = {
  loading: { tone: "idle", word: "Getting ready" },
  error: { tone: "danger", word: "Not running" },
  idle: { tone: "success", word: "Ready" },
  listening: { tone: "live", word: "Listening" },
  reading: { tone: "info", word: "Reading your lips" },
  done: { tone: "success", word: "Typed" },
  paused: { tone: "idle", word: "Paused" },
};

export function StatusWord({ status }: { status: Status }) {
  const s = STATUS[status] ?? STATUS.idle;
  return (
    <StatusLabel tone={s.tone} variant="caption" className="ms-2">
      {s.word}
    </StatusLabel>
  );
}

const FACE: Record<Exclude<Face, null>, { tone: StatusTone; word: string }> = {
  ok: { tone: "success", word: "Hush can see your lips" },
  none: { tone: "attention", word: "Can’t see your face" },
  far: { tone: "attention", word: "Move closer to the camera" },
  turned: { tone: "attention", word: "Face the camera" },
};

export function FaceWord({ face }: { face: Face }) {
  if (!face) return null;
  const f = FACE[face];
  return <StatusLabel tone={f.tone}>{f.word}</StatusLabel>;
}

/** The camera as Hush sees it, mirrored like a mirror. Only while the window shows it. */
export function Camera({ state, className }: { state: State; className?: string }) {
  if (state.phase !== "ready") {
    return <div className={`aspect-video w-full rounded-card bg-fill ${className ?? ""}`} aria-hidden="true" />;
  }
  return (
    <img
      src="./camera.mjpg"
      alt="Your camera"
      className={`aspect-video w-full rounded-card bg-fill object-cover ${className ?? ""}`}
    />
  );
}

export function talkLine(state: State) {
  return state.settings.handsfree
    ? "Mouth a sentence. Hush starts when your lips move and types when you pause."
    : `Hold ${state.settings.key}, mouth a sentence, then let go. Hush types it where your cursor is.`;
}
