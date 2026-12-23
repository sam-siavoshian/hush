// Home: the camera check and how to talk, then everything Hush typed, newest first, with one-press fixes.
import { useRef, useState, type KeyboardEvent } from "react";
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
  InlineButton,
  Input,
  ListRow,
  ListSection,
  Menu,
  MenuGroup,
  MenuGroupLabel,
  MenuItem,
  MenuPopup,
  MenuSeparator,
  MenuTrigger,
  StatTile,
  toastManager,
} from "@sam/design-system";
import { ScreenHeader, WorkspacePageContainer } from "@sam/design-system/patterns";

import { act, copyText, type Sentence, type State, type Word } from "../api";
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
      title={s.words ? <Words s={s} words={s.words} /> : s.text}
      description={s.words ? wordsLine(s.words) : undefined}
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

function wordsLine(words: Word[]) {
  if (words.some((w) => w.reread)) return "Your fix also changed the dotted words. Press a word to change it.";
  return words.some(doubted)
    ? "Hush isn’t sure about the underlined words. Press a word to change it."
    : "Press a word to change it.";
}

/** The last sentence, word by word: press a word for Hush's other guesses, or type it. Tab goes to the next
 *  word in doubt, the arrow keys to any word. Only the last sentence: it is the one Hush can still retype. */
function Words({ s, words }: { s: Sentence; words: Word[] }) {
  const [typing, setTyping] = useState<number | null>(null);
  const typingNext = useRef<number | null>(null);
  const row = useRef<HTMLSpanElement>(null);
  const firstStop = (words.find(doubted) ?? words[0])?.slot;

  // While you are choosing or typing a word, the words stay as they are.
  const choosing = (on: boolean) => void act("history/choosing", { on }).catch(() => undefined);
  const fix = async (slot: number, text: string, seen: string) => {
    try {
      // was: if Hush changed the words meanwhile, it refuses instead of changing the wrong one
      await act("history/word", { id: s.id, slot, text, was: seen });
    } catch (e) {
      toastManager.add({ type: "error", title: (e as Error).message });
    }
  };
  const focusWord = (slot: number) =>
    requestAnimationFrame(() => row.current?.querySelector<HTMLElement>(`[data-word="${slot}"]`)?.focus());
  const onKeyDown = (e: KeyboardEvent<HTMLSpanElement>) => {
    const at = (e.target as HTMLElement).dataset?.word;
    if (at === undefined || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
    const i = words.findIndex((w) => String(w.slot) === at) + (e.key === "ArrowRight" ? 1 : -1);
    if (words[i]) {
      e.preventDefault();
      focusWord(words[i].slot);
    }
  };

  return (
    <span
      ref={row}
      role="group"
      aria-label="The last sentence, word by word"
      className="flex flex-wrap items-center gap-x-1 gap-y-1"
      onKeyDown={onKeyDown}
    >
      {words.map((w) =>
        typing === w.slot ? (
          <TypeWord
            key={w.slot}
            word={w}
            onDone={(text) => {
              typingNext.current = null;
              setTyping(null);
              choosing(false);
              if (text !== null) void fix(w.slot, text, w.text);
              focusWord(w.slot);
            }}
          />
        ) : (
          <Menu key={w.slot} onOpenChange={(open) => choosing(open || typingNext.current !== null)}>
            <MenuTrigger
              render={
                <InlineButton
                  tone="picker"
                  data-word={w.slot}
                  tabIndex={doubted(w) || w.slot === firstStop ? 0 : -1}
                  aria-label={wordLabel(w)}
                  className={
                    doubted(w)
                      ? "underline decoration-warning decoration-2"
                      : w.reread
                        ? "underline decoration-dotted decoration-2"
                        : undefined
                  }
                />
              }
            >
              {w.text}
            </MenuTrigger>
            {/* the field takes the focus when a word is typed; else it goes back to the word */}
            <MenuPopup align="start" finalFocus={() => typingNext.current === null}>
              <MenuGroup>
                <MenuGroupLabel>
                  {w.alts.length ? (w.text === "_" ? "A word may be missing" : "Did you say") : "No other guess"}
                </MenuGroupLabel>
                {w.alts.map((alt) => (
                  <MenuItem key={alt} onClick={() => void fix(w.slot, alt, w.text)}>
                    {alt || (w.text === "_" ? "No word here" : "Remove this word")}
                  </MenuItem>
                ))}
              </MenuGroup>
              <MenuSeparator />
              <MenuItem
                onClick={() => {
                  typingNext.current = w.slot;
                  setTyping(w.slot);
                  choosing(true);
                }}
              >
                <PencilIcon aria-hidden="true" />
                Type the word
              </MenuItem>
            </MenuPopup>
          </Menu>
        ),
      )}
    </span>
  );
}

function wordLabel(w: Word) {
  if (w.text === "_") return "A word may be missing here";
  if (doubted(w)) return `${w.text}, Hush isn’t sure`;
  return w.reread ? `${w.text}, changed after your fix` : undefined;
}

/** Underlined: Hush doubts its own guess here. A word you put there yourself is not in doubt. */
function doubted(w: Word) {
  return w.flag && !w.changed;
}

/** A word being typed in its place in the sentence: Enter keeps it, Esc or leaving the field doesn't. */
function TypeWord({ word, onDone }: { word: Word; onDone: (text: string | null) => void }) {
  const [text, setText] = useState(word.text === "_" ? "" : word.text.replace(/[.?!]$/, ""));
  const done = useRef(false);
  const finish = (value: string | null) => {
    if (done.current) return;
    done.current = true;
    onDone(value);
  };
  return (
    <form
      className="w-36"
      onSubmit={(e) => {
        e.preventDefault();
        finish(text.trim());
      }}
    >
      <Input
        size="sm"
        aria-label="Type the word"
        value={text}
        maxLength={60}
        autoFocus
        onFocus={(e) => e.currentTarget.select()}
        onChange={(e) => setText(e.target.value)}
        onBlur={() => finish(null)}
        onKeyDown={(e) => {
          if (e.key === "Escape") finish(null);
        }}
      />
    </form>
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
