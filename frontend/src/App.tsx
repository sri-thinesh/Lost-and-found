import { useCallback, useEffect, useState } from "react";
import { fetchBackendState, submitReportsToBackend } from "./api/client";
import { LostFoundWorkspace } from "./components/LostFoundWorkspace";
import { NeuralVisualizer } from "./components/NeuralVisualizer";
import type { ReportEntry, ReportKind, ReportedPairRun } from "./types/lostFound";

function isVisualizerRoute(): boolean {
  const path = window.location.pathname.toLowerCase();
  const hash = window.location.hash.toLowerCase();
  return path.endsWith("/visualizer") || hash.includes("visualizer");
}

export function App() {
  const [visualizerMode, setVisualizerMode] = useState<boolean>(() =>
    isVisualizerRoute()
  );
  const [reports, setReports] = useState<ReportEntry[]>([]);
  const [pairRuns, setPairRuns] = useState<ReportedPairRun[]>([]);
  const [backendConnected, setBackendConnected] = useState<boolean>(false);

  const refreshState = useCallback(async () => {
    try {
      const data = await fetchBackendState();
      setReports(data.reports);
      setPairRuns(data.pair_runs);
      setBackendConnected(true);
    } catch {
      setBackendConnected(false);
    }
  }, []);

  useEffect(() => {
    void refreshState();
  }, [refreshState]);

  useEffect(() => {
    const onRouteChange = () => {
      setVisualizerMode(isVisualizerRoute());
      void refreshState();
    };
    const onFocus = () => void refreshState();
    window.addEventListener("popstate", onRouteChange);
    window.addEventListener("hashchange", onRouteChange);
    window.addEventListener("focus", onFocus);
    return () => {
      window.removeEventListener("popstate", onRouteChange);
      window.removeEventListener("hashchange", onRouteChange);
      window.removeEventListener("focus", onFocus);
    };
  }, [refreshState]);

  useEffect(() => {
    if (!visualizerMode) return;
    const timer = window.setInterval(() => {
      void refreshState();
    }, 3000);
    return () => window.clearInterval(timer);
  }, [visualizerMode, refreshState]);

  function navigateTo(targetPath: string) {
    if (window.location.pathname !== targetPath) {
      window.history.pushState({}, "", targetPath);
    }
    setVisualizerMode(isVisualizerRoute());
    void refreshState();
  }

  // Separate AI Visualizer interface inside the same website (/visualizer)
  if (visualizerMode) {
    return (
      <NeuralVisualizer
        reports={reports}
        pairRuns={pairRuns}
        backendConnected={backendConnected}
        onBackHome={() => navigateTo("/")}
      />
    );
  }

  async function handleSubmitReports(
    items: { kind: ReportKind; sentence: string }[]
  ) {
    const next = await submitReportsToBackend(items);
    setReports(next.reports);
    setPairRuns(next.pair_runs);
    setBackendConnected(true);
  }

  return (
    <LostFoundWorkspace
      reports={reports}
      onSubmitReports={handleSubmitReports}
      onOpenVisualizer={() => navigateTo("/visualizer")}
    />
  );
}

export default App;
