// Settings: the 3 choices worth having in the window, in the kit's large modal over the screen that opened it.
// Everything else (the talk key, the camera, one model or two) stays a command-line option of python -m hush.ui.
import { AppRouteModal, AppRouteModalClose, Button, ListRow, ListSection, Switch, toastManager } from "@sam/design-system";
import { ScreenHeader, WorkspacePageContainer } from "@sam/design-system/patterns";

import { act, type State } from "../api";

export function Settings({ state, onClosed }: { state: State; onClosed: () => void }) {
  const s = state.settings;
  const set = (patch: Partial<State["settings"]>) =>
    void act("settings", patch).catch((e: Error) => toastManager.add({ type: "error", title: e.message }));
  return (
    <AppRouteModal label="Settings" onClosed={onClosed}>
      <ScreenHeader title="Settings" actions={<AppRouteModalClose />} />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <WorkspacePageContainer width="readable">
          <ListSection title="Talking">
            <ListRow
              title="Hands-free"
              description={
                s.handsfree
                  ? "Hush starts when your lips move and types when you pause."
                  : `Off: hold ${s.key} while you mouth a sentence. Esc stops without typing.`
              }
              control={<Switch checked={s.handsfree} onCheckedChange={(v) => set({ handsfree: v })} aria-label="Hands-free" />}
            />
            <ListRow
              title="Copy instead of typing"
              description="Hush puts each sentence on the clipboard and you paste it. For apps that don’t take typing."
              control={<Switch checked={s.copy} onCheckedChange={(v) => set({ copy: v })} aria-label="Copy instead of typing" />}
            />
            <ListRow
              title="Learn from what you type"
              description="Hush keeps short clips of your lips with what it typed, and trains on them. They stay on this computer."
              control={<Switch checked={s.learn} onCheckedChange={(v) => set({ learn: v })} aria-label="Learn from what you type" />}
            />
          </ListSection>
          <ListSection title="Hush">
            <ListRow
              title="Quit Hush"
              description="Hush stops reading your lips until you open it again."
              control={
                <Button variant="outline" size="sm" onClick={() => void act("quit").catch(() => undefined)}>
                  Quit
                </Button>
              }
            />
          </ListSection>
        </WorkspacePageContainer>
      </div>
    </AppRouteModal>
  );
}
