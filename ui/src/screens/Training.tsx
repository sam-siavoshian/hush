// Training: mouth the sentence shown; Hush saves it when you pause and shows the next. Then train, and see the
// before and after on sentences it never trained on. The session is hush.trainer's TrainingSession.
import { useEffect } from "react";
import { PauseIcon, PlayIcon, RotateCcwIcon, SkipForwardIcon } from "lucide-react";
import {
  Alert,
  AlertDescription,
  AlertTitle,
  Button,
  Card,
  ListRow,
  ListSection,
  ProgressMeter,
  StatTile,
  StatusNote,
} from "@sam/design-system";
import { ScreenHeader, WorkspacePageContainer } from "@sam/design-system/patterns";

import { act, type State } from "../api";
import { Camera, FaceWord, StatusWord } from "../parts";

export function Training({ state }: { state: State }) {
  const t = state.training;
  const ready = state.phase === "ready";
  useEffect(() => {
    if (!ready) return;
    void act("training/open", { open: true }).catch(() => undefined);
    return () => void act("training/open", { open: false }).catch(() => undefined);
  }, [ready]);

  const pct = (x?: number) => (x === undefined ? "–" : `${Math.round(x * 100)}%`);
  const r = t.report;
  return (
    <>
      <ScreenHeader title="Training" status={<StatusWord status={state.status} />} />
      <WorkspacePageContainer width="readable">
        <p className="max-w-prose text-reading text-muted-foreground">
          Your silent lips look different from the people Hush learned from. Mouth each sentence at a natural pace,
          as if someone across the room is reading your lips. Hush saves it when you pause and shows the next one.
        </p>

        <Card variant="solid" padding="responsive" className="grid gap-5 sm:grid-cols-[minmax(0,1fr)_minmax(0,13rem)]">
          <div className="flex min-w-0 flex-col gap-4">
            <span className="text-xs text-muted-foreground">
              {t.paused ? "Paused" : t.pack === "mine" ? "Mouth this sentence (from your writing)" : "Mouth this sentence"}
            </span>
            <p className="text-headline text-foreground" aria-live="polite">
              {!ready ? "Getting ready…" : t.prompt ?? "You’ve recorded every sentence. Add your own in Dictionary."}
            </p>
            <div className="flex flex-wrap gap-2">
              <Button variant="outline" size="sm" onClick={() => void act("training/redo")} disabled={!t.sessionClips}>
                <RotateCcwIcon aria-hidden="true" />
                Redo the last one
              </Button>
              <Button variant="ghost" size="sm" onClick={() => void act("training/skip")} disabled={!t.prompt}>
                <SkipForwardIcon aria-hidden="true" />
                Skip
              </Button>
              <Button variant="ghost" size="sm" onClick={() => void act("training/pause")} disabled={!ready}>
                {t.paused ? <PlayIcon aria-hidden="true" /> : <PauseIcon aria-hidden="true" />}
                {t.paused ? "Resume" : "Pause"}
              </Button>
            </div>
          </div>
          <div className="flex flex-col gap-2">
            <Camera state={state} />
            <FaceWord face={state.face} />
          </div>
        </Card>

        {t.lastRead ? (
          t.lastRead.wrong === 0 ? (
            <StatusNote tone="done">Hush read the last one right.</StatusNote>
          ) : (
            <Alert variant="note">
              <AlertTitle>
                Hush read the last one as “{t.lastRead.heard}”
              </AlertTitle>
              <AlertDescription>
                {t.lastRead.wrong} of {t.lastRead.words} words off. Sentences it gets wrong teach it the most.
              </AlertDescription>
            </Alert>
          )
        ) : null}

        <ListSection title="Your progress">
          <ListRow
            title={`${t.clips} of ${t.goal} sentences`}
            description={
              t.clips < 30
                ? "30 sentences make a real difference. More keeps helping."
                : "Train now, or keep going. More sentences keep helping."
            }
            status={
              t.running ? (
                <StatusNote tone="working">{t.progress || "Training…"}</StatusNote>
              ) : t.accuracy !== null ? (
                `This session: ${t.sessionClips} sentences, Hush got ${Math.round(t.accuracy * 100)}% of the words.`
              ) : undefined
            }
            control={
              <Button
                onClick={() => void act("training/train").catch(() => undefined)}
                disabled={!t.canTrain || t.running || !ready}
                loading={t.running}
              >
                Train now
              </Button>
            }
          >
            <ProgressMeter className="mt-3" value={t.clips} max={t.goal} label="Sentences recorded" />
          </ListRow>
          {r ? (
            <ListRow
              title="Your personal model"
              description={
                r.heldout
                  ? `Checked on ${r.heldout} sentences it never trained on. ${r.installed ? "Hush uses it now." : "It wasn’t better yet, so Hush kept the one before."}`
                  : `Trained on ${r.clips ?? t.clips} sentences. The before and after check starts at about 60 sentences.`
              }
            >
              {r.heldout ? (
                <div className="grid grid-cols-2 gap-4 pt-3">
                  <StatTile variant="plain" label="Words wrong before" value={pct(r.original_wer)} />
                  <StatTile variant="plain" label="With your model" value={pct(r.new_wer)} />
                </div>
              ) : null}
            </ListRow>
          ) : null}
        </ListSection>
      </WorkspacePageContainer>
    </>
  );
}
