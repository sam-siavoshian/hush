// Hush's window: three screens in a sidebar (Home, Dictionary, Training) and Settings over them.
// The work happens in the app you're writing in; this window is where you look back, fix and teach.
import { useEffect, useRef, useState, type CSSProperties } from "react";
import { BookOpenIcon, GraduationCapIcon, HouseIcon, SettingsIcon } from "lucide-react";
import {
  Button,
  ProblemCard,
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarHeader,
  SidebarInset,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarProvider,
  LoadingState,
  StatusLabel,
  toastManager,
} from "@sam/design-system";

import { act, useHush, type State } from "./api";
import { Home } from "./screens/Home";
import { Dictionary } from "./screens/Dictionary";
import { Training } from "./screens/Training";
import { Settings } from "./screens/Settings";

type Screen = "home" | "dictionary" | "training";
const SCREENS: { id: Screen; label: string; icon: typeof HouseIcon }[] = [
  { id: "home", label: "Home", icon: HouseIcon },
  { id: "dictionary", label: "Dictionary", icon: BookOpenIcon },
  { id: "training", label: "Training", icon: GraduationCapIcon },
];

function initialScreen(): Screen {
  const h = window.location.hash.slice(1);
  return h === "dictionary" || h === "training" ? h : "home";
}

export function App() {
  const state = useHush();
  const [screen, setScreen] = useState<Screen>(initialScreen);
  const [settingsOpen, setSettingsOpen] = useState(window.location.hash === "#settings");
  useMessages(state);

  const go = (s: Screen) => {
    setScreen(s);
    history.replaceState(null, "", `#${s}`);
  };

  return (
    <SidebarProvider className="h-dvh! min-h-0!" style={{ "--sidebar-width": "13rem" } as CSSProperties}>
      <Sidebar collapsible="none" aria-label="Sections">
        <SidebarHeader className="flex-row items-center gap-2 px-4 pt-4 pb-2">
          <span className="text-sm font-semibold text-foreground">Hush</span>
          {state?.model.personal ? <StatusLabel tone="info">Trained on you</StatusLabel> : null}
        </SidebarHeader>
        <SidebarContent>
          <SidebarGroup>
            <SidebarMenu>
              {SCREENS.map(({ id, label, icon: Icon }) => (
                <SidebarMenuItem key={id}>
                  <SidebarMenuButton isActive={screen === id} onClick={() => go(id)}>
                    <Icon aria-hidden="true" />
                    <span>{label}</span>
                  </SidebarMenuButton>
                </SidebarMenuItem>
              ))}
            </SidebarMenu>
          </SidebarGroup>
        </SidebarContent>
        <SidebarFooter>
          <SidebarMenu>
            <SidebarMenuItem>
              <SidebarMenuButton onClick={() => setSettingsOpen(true)}>
                <SettingsIcon aria-hidden="true" />
                <span>Settings</span>
              </SidebarMenuButton>
            </SidebarMenuItem>
          </SidebarMenu>
        </SidebarFooter>
      </Sidebar>
      <SidebarInset className="min-h-0 overflow-y-auto">
        {!state ? (
          <div className="p-6">
            <LoadingState variant="rows" label="Opening Hush" />
          </div>
        ) : (
          <>
            {state.phase === "error" ? <StartProblem state={state} /> : null}
            {screen === "home" ? <Home state={state} /> : null}
            {screen === "dictionary" ? <Dictionary state={state} /> : null}
            {screen === "training" ? <Training state={state} /> : null}
          </>
        )}
      </SidebarInset>
      {state && settingsOpen ? <Settings state={state} onClosed={() => setSettingsOpen(false)} /> : null}
    </SidebarProvider>
  );
}

/** Hush couldn't start (no camera, a missing model) or the window lost it. */
function StartProblem({ state }: { state: State }) {
  const [busy, setBusy] = useState(false);
  const lost = (state.error ?? "").startsWith("Can’t reach Hush");
  return (
    <div className="px-5 pt-5 sm:px-6">
      <ProblemCard
        title={lost ? "Can’t reach Hush" : "Hush couldn’t start"}
        doing={lost ? "The window keeps trying to reconnect." : (state.error ?? undefined)}
        ask={lost ? "Start Hush again if it was closed." : "Check that your camera is free and plugged in, then try again."}
        actionLabel="Try again"
        actionBusy={busy}
        onAction={() => {
          setBusy(true);
          void act("retry")
            .catch(() => undefined)
            .finally(() => setBusy(false));
        }}
      />
    </div>
  );
}

/** What just happened (too short, can't see you, words learned) as a toast in the window. The bar says it too. */
function useMessages(state: State | null) {
  const seen = useRef<number | null>(null);
  const id = state?.message?.id ?? null;
  useEffect(() => {
    const m = state?.message;
    if (!m || m.id === seen.current) return;
    seen.current = m.id;
    toastManager.add({ title: m.text, type: m.tone === "problem" ? "warning" : "info", timeout: 4000 });
  }, [id]); // eslint-disable-line react-hooks/exhaustive-deps
}
