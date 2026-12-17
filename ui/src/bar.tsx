// The floating bar: a small capsule at the foot of the screen, over every app. It never takes focus, so the
// app you're writing in keeps the cursor. Quiet while Hush waits; while you mouth, it moves with your lips;
// then it reads, and says what went wrong if something did. A press starts or stops, like the talk key.
import "@sam/design-system/fonts";
import "./index.css";

import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { CheckIcon } from "lucide-react";
import { Button, Spinner } from "@sam/design-system";
import { cn } from "@sam/design-system/utils";

import { act, useHush, type State } from "./api";

function Bar() {
  const state = useHush();
  const [hover, setHover] = useState(false);
  useEffect(() => {
    document.documentElement.classList.add("bg-transparent");
    document.body.classList.add("bg-transparent");
  }, []);
  const view = state ? what(state, hover) : { kind: "idle" as const };
  return (
    <div className="flex h-dvh items-end justify-center pb-3">
      <Button
        variant="primary"
        shape="capsule"
        size="xs"
        aria-label={state?.status === "listening" ? "Stop" : "Start"}
        onMouseEnter={() => setHover(true)}
        onMouseLeave={() => setHover(false)}
        onClick={() => void act("toggle").catch(() => undefined)}
        className={cn(
          "justify-center overflow-hidden shadow-float transition-[width] duration-(--motion-enter) ease-out motion-reduce:transition-none",
          view.kind === "idle" && "w-10",
          (view.kind === "listening" || view.kind === "reading") && "w-28",
          view.kind === "done" && "w-14",
          view.kind === "text" && "max-w-80",
        )}
      >
        {view.kind === "listening" ? <Lips level={state?.level ?? []} /> : null}
        {view.kind === "reading" ? <Spinner size="sm" /> : null}
        {view.kind === "done" ? <CheckIcon aria-hidden="true" /> : null}
        {view.kind === "text" ? <span className="truncate">{view.text}</span> : null}
      </Button>
    </div>
  );
}

type View =
  | { kind: "idle" }
  | { kind: "listening" }
  | { kind: "reading" }
  | { kind: "done" }
  | { kind: "text"; text: string };

function what(s: State, hover: boolean): View {
  if (s.phase === "loading") return { kind: "text", text: "Hush is getting ready" };
  if (s.phase === "error") return { kind: "text", text: "Hush isn’t running" };
  if (s.status === "listening") return { kind: "listening" };
  if (s.status === "reading") return { kind: "reading" };
  if (s.message) return { kind: "text", text: s.message.text };
  if (s.status === "done") return { kind: "done" };
  if (hover) return { kind: "text", text: `Press or hold ${s.settings.key}` };
  return { kind: "idle" };
}

/** Your lips, as bars: how open they were over the last second. */
function Lips({ level }: { level: number[] }) {
  const bars = level.slice(-14);
  return (
    <span className="flex h-4 items-center gap-0.5" aria-hidden="true">
      {bars.map((v, i) => (
        <span
          key={i}
          className="h-4 w-0.5 rounded-capsule bg-primary-foreground transition-transform duration-(--motion-fast) ease-out motion-reduce:transition-none"
          style={{ transform: `scaleY(${Math.max(0.15, Math.min(1, v))})` }}
        />
      ))}
    </span>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Bar />
  </StrictMode>,
);
