import "@sam/design-system/fonts";
import "./index.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { ToastProvider, TooltipProvider } from "@sam/design-system";

import { App } from "./App";
import { reportFocus } from "./api";

reportFocus();
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <TooltipProvider>
      <ToastProvider>
        <App />
      </ToastProvider>
    </TooltipProvider>
  </StrictMode>,
);
