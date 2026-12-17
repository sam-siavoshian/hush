// Home: the camera check and how to talk, then everything Hush typed, newest first, with one-press fixes.
import { useState } from "react";
import { CopyIcon, PencilIcon, Trash2Icon } from "lucide-react";
import {
  Badge,
  Button,
  Card,
  Dialog,
  DialogClose,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogPanel,
  DialogPopup,
  DialogTitle,
  EmptyState,
  Field,
  IconButton,
  Input,
  ListRow,
  ListSection,
  StatTile,
  toastManager,
} from "@sam/design-system";
import { ScreenHeader, WorkspacePageContainer } from "@sam/design-system/patterns";

import { act, copyText, type Sentence, type State } from "../api";
import { Camera, FaceWord, StatusWord, talkLine } from "../parts";

export function Home({ state }: { state: State }) {
  const [fixing, setFixing] = useState<Sentence | null>(null);
  const days = byDay(state.history);
  return (
    <>
      <ScreenHeader title="Home" status={<StatusWord status={state.status} />} />
      <WorkspacePageContainer width="readable">
        <Card variant="solid" padding="responsive" className="grid gap-5 sm:grid-cols-[minmax(0,15rem)_minmax(0,1fr)] sm:items-center">
          <Camera state={state} />
          <div className="flex min-w-0 flex-col gap-3">
            <p className="text-reading text-foreground">{talkLine(state)}</p>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
              <FaceWord face={state.face} />
            </div>
            <div className="grid grid-cols-2 gap-4 pt-1">
              <StatTile variant="plain" label="Words today" value={state.stats.wordsToday} />
              <StatTile variant="plain" label="Words with Hush" value={state.stats.words} />
            </div>
          </div>
        </Card>

        {days.length === 0 ? (
          <EmptyState
            title="Nothing typed yet"
            description="What you mouth shows up here too, so you can copy it or fix a word."
          />
        ) : (
          days.map(([day, items]) => (
            <ListSection key={day} title={day}>
              {items.map((s, i) => (
                <SentenceRow key={s.id} s={s} latest={day === days[0]?.[0] && i === 0} onFix={() => setFixing(s)} />
              ))}
            </ListSection>
          ))
        )}
      </WorkspacePageContainer>
      <FixDialog sentence={fixing} learn={state.settings.learn} onClose={() => setFixing(null)} />
    </>
  );
}

function SentenceRow({ s, latest, onFix }: { s: Sentence; latest: boolean; onFix: () => void }) {
  const showAlts = (latest || s.unsure) && s.alts.length > 0 && !s.fixed;
  return (
    <ListRow
      title={s.text}
      media={<span className="w-14 whitespace-nowrap text-xs tabular-nums text-faint">{timeOf(s.time)}</span>}
      status={
        s.unsure || s.copied || s.fixed ? (
          <span className="flex flex-wrap gap-1.5">
            {s.unsure && !s.fixed ? <Badge variant="warning">Not sure</Badge> : null}
            {s.fixed ? <Badge variant="success">Fixed</Badge> : null}
            {s.copied ? <Badge variant="outline">Copied, not typed</Badge> : null}
          </span>
        ) : undefined
      }
      control={
        <>
          <IconButton label="Copy" onClick={() => void copy(s.text)}>
            <CopyIcon />
          </IconButton>
          <IconButton label="Fix" onClick={onFix}>
            <PencilIcon />
          </IconButton>
          <IconButton label="Remove from history" onClick={() => void act("history/remove", { id: s.id })}>
            <Trash2Icon />
          </IconButton>
        </>
      }
    >
      {showAlts ? (
        <div className="flex flex-wrap items-center gap-1.5 pt-2 ps-17">
          <span className="text-xs text-muted-foreground">Or did you say</span>
          {s.alts.map((alt) => (
            <Button key={alt} variant="outline" size="xs" onClick={() => void use(s, alt)}>
              {alt}
            </Button>
          ))}
        </div>
      ) : null}
    </ListRow>
  );
}

async function copy(text: string) {
  const ok = await copyText(text);
  toastManager.add({ title: ok ? "Copied." : "Couldn’t copy. Select the words and copy them yourself.", timeout: 1800 });
}

/** Swap a sentence for what you meant: Hush copies it (paste it over the old one) and learns from it. */
async function use(s: Sentence, text: string) {
  try {
    await act("history/use", { id: s.id, text });
    const ok = await copyText(text);
    toastManager.add({
      title: ok ? "Copied. Paste it over the old sentence." : "Fixed.",
      description: s.canTeach ? "Hush learns from this fix." : undefined,
      timeout: 3500,
    });
  } catch (e) {
    toastManager.add({ type: "error", title: (e as Error).message });
  }
}

function FixDialog({ sentence, learn, onClose }: { sentence: Sentence | null; learn: boolean; onClose: () => void }) {
  const [text, setText] = useState("");
  const [shown, setShown] = useState<string | null>(null);
  if (sentence && shown !== sentence.id) {
    setShown(sentence.id);
    setText(sentence.text);
  }
  const save = async (value: string) => {
    if (!sentence) return;
    await use(sentence, value);
    onClose();
  };
  return (
    <Dialog open={sentence !== null} onOpenChange={(o) => (o ? undefined : onClose())}>
      <DialogPopup>
        <DialogHeader>
          <DialogTitle>Fix this sentence</DialogTitle>
          <DialogDescription>
            {sentence?.canTeach && learn
              ? "Hush copies the right one for you to paste, and learns from it."
              : "Hush copies the right one for you to paste."}
          </DialogDescription>
        </DialogHeader>
        <DialogPanel className="flex flex-col gap-4">
          {sentence && sentence.alts.length ? (
            <div className="flex flex-col items-start gap-1.5">
              <span className="text-xs text-muted-foreground">Hush’s other guesses</span>
              {sentence.alts.map((alt) => (
                <Button key={alt} variant="outline" size="sm" onClick={() => void save(alt)}>
                  {alt}
                </Button>
              ))}
            </div>
          ) : null}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void save(text);
            }}
          >
            <Field label="What you said" htmlFor="fix-text">
              <Input id="fix-text" value={text} onChange={(e) => setText(e.target.value)} autoFocus />
            </Field>
          </form>
        </DialogPanel>
        <DialogFooter>
          <DialogClose render={<Button variant="ghost" />}>Cancel</DialogClose>
          <Button kbd="enter" onClick={() => void save(text)} disabled={!text.trim()}>
            Use this
          </Button>
        </DialogFooter>
      </DialogPopup>
    </Dialog>
  );
}

function byDay(history: Sentence[]): [string, Sentence[]][] {
  const out = new Map<string, Sentence[]>();
  const today = new Date().toDateString();
  const yesterday = new Date(Date.now() - 864e5).toDateString();
  for (const s of history) {
    const d = new Date(s.time * 1000);
    const k = d.toDateString();
    const label =
      k === today ? "Today" : k === yesterday ? "Yesterday" : d.toLocaleDateString(undefined, { weekday: "long", month: "long", day: "numeric" });
    out.set(label, [...(out.get(label) ?? []), s]);
  }
  return [...out.entries()];
}

function timeOf(t: number) {
  return new Date(t * 1000).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
}
