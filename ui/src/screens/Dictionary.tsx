// Dictionary: names, jargon and short forms Hush should favor (~/.hush/vocabulary.txt, read by hush.bias).
import { useState } from "react";
import { SparklesIcon, Trash2Icon } from "lucide-react";
import {
  Badge,
  Button,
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
  Textarea,
  toastManager,
} from "@sam/design-system";
import { ScreenHeader, WorkspacePageContainer } from "@sam/design-system/patterns";

import { act, type State } from "../api";

export function Dictionary({ state }: { state: State }) {
  const [words, setWords] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [writing, setWriting] = useState(false);

  const add = async () => {
    if (!words.trim()) {
      setError("Write a word, or a few with commas between them.");
      return;
    }
    setBusy(true);
    try {
      const r = await act("vocab/add", { words });
      const n = r.added?.length ?? 0;
      toastManager.add({ title: n ? `Added ${n} ${n === 1 ? "word" : "words"}.` : "Already in your dictionary.", timeout: 2000 });
      setWords("");
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <ScreenHeader
        title="Dictionary"
        actions={
          <Button variant="ghost" size="sm" onClick={() => setWriting(true)}>
            Add from your writing
          </Button>
        }
      />
      <WorkspacePageContainer width="readable">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void add();
          }}
        >
          <Field
            label="Add words"
            htmlFor="new-words"
            hint="Names, jargon and short forms you use. Hush favors them when your lips fit them."
            error={error}
          >
            <div className="flex gap-2">
              <Input
                id="new-words"
                placeholder="auth, prod, database, DB"
                value={words}
                onChange={(e) => setWords(e.target.value)}
              />
              <Button type="submit" loading={busy}>
                Add
              </Button>
            </div>
          </Field>
        </form>

        {state.vocab.length === 0 ? (
          <EmptyState
            icon={<SparklesIcon />}
            title="No words yet"
            description="Add the names and jargon you use. Hush also adds rare words from the sentences you fix."
          />
        ) : (
          <ListSection title={`${state.vocab.length} ${state.vocab.length === 1 ? "word" : "words"}`}>
            {state.vocab.map((v) => (
              <ListRow
                key={v.word}
                variant="item"
                title={v.word}
                status={v.learned ? <Badge variant="secondary">Learned from you</Badge> : undefined}
                control={
                  <IconButton label={`Remove ${v.word}`} onClick={() => void act("vocab/remove", { word: v.word })}>
                    <Trash2Icon />
                  </IconButton>
                }
              />
            ))}
          </ListSection>
        )}
      </WorkspacePageContainer>
      <WritingDialog open={writing} onOpenChange={setWriting} />
    </>
  );
}

function WritingDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const save = async () => {
    setBusy(true);
    try {
      const r = await act("vocab/import", { text });
      const w = r.added?.length ?? 0;
      const s = r.sentences ?? 0;
      toastManager.add({
        title: `Added ${w} ${w === 1 ? "word" : "words"} and ${s} training ${s === 1 ? "sentence" : "sentences"}.`,
        description: s ? "Your sentences come first in Training." : undefined,
        timeout: 4000,
      });
      setText("");
      onOpenChange(false);
    } catch (e) {
      toastManager.add({ type: "error", title: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogPopup>
        <DialogHeader>
          <DialogTitle>Add from your writing</DialogTitle>
          <DialogDescription>
            Paste emails, notes or messages you wrote. Hush adds the rare words you use more than once, and your
            sentences to Training. It stays on this computer.
          </DialogDescription>
        </DialogHeader>
        <DialogPanel>
          <Field label="Your writing" htmlFor="writing">
            <Textarea id="writing" size="lg" value={text} onChange={(e) => setText(e.target.value)} />
          </Field>
        </DialogPanel>
        <DialogFooter>
          <DialogClose render={<Button variant="ghost" />}>Cancel</DialogClose>
          <Button onClick={() => void save()} loading={busy} disabled={!text.trim()}>
            Add
          </Button>
        </DialogFooter>
      </DialogPopup>
    </Dialog>
  );
}
