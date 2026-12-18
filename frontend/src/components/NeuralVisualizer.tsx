import { useMemo, useState } from "react";
import { ArrowLeft, ArrowRight, CheckCircle2, ChevronDown, Cpu, XCircle } from "lucide-react";
import type { ReportEntry, ReportedPairRun } from "../types/lostFound";
import { TypoNeuralHero } from "./TypoNeuralHero";
import { TypoRunDataSection } from "./TypoRunDataSection";

interface NeuralVisualizerProps {
  reports: ReportEntry[];
  pairRuns: ReportedPairRun[];
  backendConnected: boolean;
  onBackHome: () => void;
}

type ActiveNode =
  | { layer: "typo"; index: 0 }
  | { layer: "input"; index: number }
  | { layer: "hidden"; index: number }
  | { layer: "output"; index: 0 };

const INPUT_LABELS = [
  "Item Category",
  "Description",
  "Colour",
  "Location",
  "Date / Time",
];

const IDLE_WEIGHTS_IH: number[][] = Array.from({ length: 20 }, (_, h) =>
  Array.from({ length: 5 }, (_, i) =>
    Number(Math.sin((h + 1) * 1.7 + (i + 1) * 2.3).toFixed(3))
  )
);
const IDLE_WEIGHTS_HO: number[] = Array.from({ length: 20 }, (_, h) =>
  Number(Math.cos((h + 1) * 1.3).toFixed(3))
);

export function NeuralVisualizer({
  reports,
  pairRuns,
  backendConnected,
  onBackHome,
}: NeuralVisualizerProps) {
  const lostCount = useMemo(
    () => reports.filter((r) => r.kind === "lost").length,
    [reports]
  );
  const foundCount = useMemo(
    () => reports.filter((r) => r.kind === "found").length,
    [reports]
  );

  const [selectedPairId, setSelectedPairId] = useState<string>("");
  const [typoExpanded, setTypoExpanded] = useState<boolean>(false);
  const [selectedTypoTraceId, setSelectedTypoTraceId] = useState<string>("");
  const [hoveredNode, setHoveredNode] = useState<ActiveNode | null>(null);
  const [pinnedNode, setPinnedNode] = useState<ActiveNode | null>(null);

  const activePair =
    pairRuns.find((p) => p.id === selectedPairId) ?? pairRuns[0] ?? null;
  const typoTraces = activePair?.typo_traces ?? [];
  const activeTypoTrace =
    typoTraces.find((t) => t.id === selectedTypoTraceId) ?? typoTraces[0] ?? null;
  const focusNode = hoveredNode ?? pinnedNode;

  const typoCenter = { x: 135, y: 345 };
  const inputPositions = INPUT_LABELS.map((_, idx) => ({
    x: 410,
    y: 120 + idx * 112,
  }));
  const hiddenPositions = Array.from({ length: 20 }, (_, idx) => ({
    x: 750,
    y: 58 + idx * 30,
  }));
  const outputPos = { x: 1095, y: 345 };

  function isTypoToInputActive(iIdx: number): boolean {
    if (!focusNode) return true;
    if (focusNode.layer === "typo") return true;
    if (focusNode.layer === "input") return focusNode.index === iIdx;
    return false;
  }

  function isInputToHiddenActive(iIdx: number, hIdx: number): boolean {
    if (!focusNode) return true;
    if (focusNode.layer === "input") return focusNode.index === iIdx;
    if (focusNode.layer === "hidden") return focusNode.index === hIdx;
    return false;
  }

  function isHiddenToOutputActive(hIdx: number): boolean {
    if (!focusNode) return true;
    if (focusNode.layer === "hidden") return focusNode.index === hIdx;
    if (focusNode.layer === "output") return true;
    return false;
  }

  const focusSummary = useMemo(() => {
    if (!focusNode) return null;
    if (focusNode.layer === "typo") {
      const fixes = activePair
        ? [...activePair.typo_corrections.lost, ...activePair.typo_corrections.found]
        : [];
      const firstTrace = typoTraces[0] ?? null;
      return {
        title: "Stage 0 · Typo Net",
        spec:
          fixes.length > 0
            ? `${fixes.length} fixed · top ${(fixes[0].confidence * 100).toFixed(1)}%`
            : firstTrace
            ? `Clean · ${firstTrace.neural_trace.output_neuron.likelihood_pct.toFixed(1)}%`
            : "Click to expand",
        detail:
          fixes.length > 0
            ? `${fixes.map((f) => `${f.from} → ${f.to} (${(f.confidence * 100).toFixed(1)}%)`).join(" · ")} · Click to inspect Typo Net`
            : "Click to inspect Typo Net and its output reading.",
      };
    }
    if (focusNode.layer === "input") {
      if (activePair) {
        const inp = activePair.neural_trace.input_neurons[focusNode.index];
        const feat = activePair.feature_breakdown[focusNode.index];
        return {
          title: `Input I${focusNode.index + 1} · ${inp.name}`,
          spec: `Value: ${inp.value.toFixed(4)} · dP/dx: ${inp.sensitivity_dP_dx >= 0 ? "+" : ""}${inp.sensitivity_dP_dx.toFixed(3)}`,
          detail: feat.reason,
        };
      }
      return {
        title: `Input Neuron I${focusNode.index + 1} · ${INPUT_LABELS[focusNode.index]}`,
        spec: "Range [0.00 – 1.00] · Missing field = 0.50 neutral",
        detail: "Submit at least one Lost and one Found report on / to see live scores.",
      };
    }
    if (focusNode.layer === "hidden") {
      if (activePair) {
        const h = activePair.neural_trace.hidden_neurons[focusNode.index];
        return {
          title: `Hidden Detective H${h.index + 1} (tanh)`,
          spec: `a=${h.activation >= 0 ? "+" : ""}${h.activation.toFixed(3)} · W2=${h.output_weight >= 0 ? "+" : ""}${h.output_weight.toFixed(3)} · contrib=${h.contribution_to_logit >= 0 ? "+" : ""}${h.contribution_to_logit.toFixed(3)}`,
          detail: `bias=${h.bias.toFixed(3)} · W1=[${h.incoming_weights.map((w) => w.toFixed(2)).join(", ")}]`,
        };
      }
      const wOut = IDLE_WEIGHTS_HO[focusNode.index];
      return {
        title: `Hidden Detective H${focusNode.index + 1}`,
        spec: `Activation: tanh · Structural W2: ${wOut >= 0 ? "+" : ""}${wOut.toFixed(3)}`,
        detail: "Combines the 5 similarity inputs non-linearly.",
      };
    }
    if (activePair) {
      const out = activePair.neural_trace.output_neuron;
      return {
        title: "Output Neuron · Sigmoid Decision Gate",
        spec: `Likelihood: ${out.likelihood_pct.toFixed(2)}% · Logit: ${out.logit >= 0 ? "+" : ""}${out.logit.toFixed(3)}`,
        detail: out.notify
          ? `Above threshold (${(out.threshold * 100).toFixed(0)}%) → NOTIFY MATCH`
          : `Below threshold (${(out.threshold * 100).toFixed(0)}%) → NO NOTIFICATION`,
      };
    }
    return {
      title: "Output Neuron · Sigmoid Decision Gate",
      spec: "Threshold: 0.55 (55%) · Binary Cross-Entropy",
      detail: "Submit at least one Lost and one Found sentence on / to run live inference.",
    };
  }, [focusNode, activePair]);

  const outNeuron = activePair?.neural_trace.output_neuron ?? null;
  const typoCount = activePair
    ? activePair.typo_corrections.lost.length + activePair.typo_corrections.found.length
    : 0;

  return (
    <div className="min-h-screen bg-[#03060E] text-slate-100 overflow-x-hidden">
      {/* SCREEN 1 (100svh): ONLY THE BIG VISUAL REPRESENTATION OF THE AI MODEL */}
      <section className="relative min-h-[100svh] w-full flex flex-col justify-between bg-[radial-gradient(ellipse_at_50%_40%,rgba(34,211,238,0.09),rgba(15,23,42,0.4)_50%,#03060E_85%)]">
        <div className="relative z-10 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 px-4 sm:px-10 pt-4 sm:pt-5">
          <div className="flex flex-wrap items-center gap-3">
            <a
              href="/"
              onClick={(e) => {
                e.preventDefault();
                onBackHome();
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#080E1E]/90 hover:border-cyan-400/50 hover:text-cyan-300 px-3 py-1 text-xs sm:text-sm font-mono text-slate-200 transition cursor-pointer"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Lost & Found
            </a>
            <div className="flex items-center gap-2 text-xs sm:text-sm font-mono tracking-widest uppercase text-cyan-300">
              <Cpu className="h-4 w-4 text-cyan-400 shrink-0" />
              <span>
                {typoExpanded ? "Stage 0 · Typo Net" : "Neural Architecture"}
              </span>
            </div>
            {typoExpanded && (
              <button
                type="button"
                onClick={() => {
                  setTypoExpanded(false);
                  setHoveredNode(null);
                  setPinnedNode(null);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-400/50 bg-cyan-500/15 hover:bg-cyan-500/25 px-3 py-1 text-xs sm:text-sm font-mono text-cyan-200 transition cursor-pointer"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                Full Network (5→20→1)
              </button>
            )}
          </div>
          <div className="text-xs sm:text-sm font-mono text-slate-300 break-words">
            {activePair
              ? `${activePair.lost.sentence.slice(0, 36)}${
                  activePair.lost.sentence.length > 36 ? "…" : ""
                } ↔ ${activePair.found.sentence.slice(0, 36)}${
                  activePair.found.sentence.length > 36 ? "…" : ""
                }`
              : backendConnected
              ? "AI Engine Connected · Waiting for Lost + Found Pair"
              : "Connecting to backend..."}
          </div>
        </div>

        {typoExpanded ? (
          <TypoNeuralHero
            traces={typoTraces}
            activeTrace={activeTypoTrace}
            onSelectTrace={setSelectedTypoTraceId}
          />
        ) : (
        <div className="relative flex-1 flex items-center justify-center px-2 sm:px-8 py-3 sm:py-4">
          {/* Mobile Vertical Neural Architecture (< md) */}
          <svg
            viewBox="0 0 420 740"
            className="block md:hidden w-full h-auto max-h-[80svh] select-none"
          >
            <defs>
              <pattern
                id="obsidianGridMobile"
                width="22"
                height="22"
                patternUnits="userSpaceOnUse"
              >
                <circle cx="1.5" cy="1.5" r="0.9" fill="#1E293B" opacity="0.6" />
              </pattern>
              <filter id="nodeGlowMobile" x="-50%" y="-50%" width="200%" height="200%">
                <feGaussianBlur stdDeviation="4" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            <rect width="420" height="740" fill="url(#obsidianGridMobile)" />

            {/* Stage 0 Typo Net Box */}
            <g
              role="button"
              aria-label="Expand Typo Net neural network"
              className="cursor-pointer"
              onClick={() => {
                setTypoExpanded(true);
                setHoveredNode(null);
                setPinnedNode(null);
              }}
            >
              <rect
                x="105"
                y="18"
                width="210"
                height="74"
                rx="16"
                fill="#070E1F"
                stroke={
                  focusNode?.layer === "typo" || typoCount > 0
                    ? "#22D3EE"
                    : "#1E3A5F"
                }
                strokeWidth="2"
                filter="url(#nodeGlowMobile)"
              />
              <text
                x="210"
                y="46"
                textAnchor="middle"
                fill="#F1F5F9"
                fontSize="14"
                fontWeight="600"
                fontFamily="Space Grotesk"
              >
                Stage 0 · Typo Net
              </text>
              <text
                x="210"
                y="70"
                textAnchor="middle"
                fill="#67E8F9"
                fontSize="12"
                fontFamily="JetBrains Mono"
              >
                {activePair
                  ? typoCount > 0 && typoTraces[0]
                    ? `${typoCount} fixed · ${typoTraces[0].neural_trace.output_neuron.likelihood_pct.toFixed(1)}%`
                    : typoTraces[0]
                    ? `clean · ${typoTraces[0].neural_trace.output_neuron.likelihood_pct.toFixed(1)}%`
                    : "clean"
                  : "tap to inspect"}
              </text>
            </g>

            {/* Typo -> 5 Inputs vertical fan */}
            {[46, 128, 210, 292, 374].map((ix, idx) => (
              <path
                key={`mti-${idx}`}
                d={`M 210 92 C 210 130, ${ix} 125, ${ix} 156`}
                fill="none"
                stroke="#38BDF8"
                strokeWidth="1.6"
                strokeOpacity="0.55"
                className="animate-signal-flow"
              />
            ))}

            {/* 5 Inputs -> 20 Hidden (2 rows of 10) */}
            {Array.from({ length: 20 }, (_, hIdx) => {
              const hx = 42 + (hIdx % 10) * 37.3;
              const hy = hIdx < 10 ? 336 : 396;
              return [46, 128, 210, 292, 374].map((ix, iIdx) => {
                const liveH = activePair?.neural_trace.hidden_neurons[hIdx];
                const liveI = activePair?.neural_trace.input_neurons[iIdx];
                const w = liveH
                  ? liveH.incoming_weights[iIdx] * (liveI?.value ?? 1)
                  : IDLE_WEIGHTS_IH[hIdx][iIdx];
                const active = isInputToHiddenActive(iIdx, hIdx);
                const mag = Math.min(1, Math.abs(w) / 1.5);
                return (
                  <path
                    key={`mih-${iIdx}-${hIdx}`}
                    d={`M ${ix} 214 C ${ix} 270, ${hx} 275, ${hx} ${hy - 13}`}
                    fill="none"
                    stroke={w >= 0 ? "#22D3EE" : "#FB7185"}
                    strokeWidth={active ? 0.65 + mag * 1.2 : 0.4}
                    strokeOpacity={active ? 0.14 + mag * 0.45 : 0.04}
                  />
                );
              });
            })}

            {/* 20 Hidden -> Output */}
            {Array.from({ length: 20 }, (_, hIdx) => {
              const hx = 42 + (hIdx % 10) * 37.3;
              const hy = hIdx < 10 ? 336 : 396;
              const liveH = activePair?.neural_trace.hidden_neurons[hIdx];
              const signal = liveH ? liveH.contribution_to_logit : IDLE_WEIGHTS_HO[hIdx];
              const active = isHiddenToOutputActive(hIdx);
              const mag = Math.min(1, Math.abs(signal) / 2.0);
              return (
                <path
                  key={`mho-${hIdx}`}
                  d={`M ${hx} ${hy + 13} C ${hx} 475, 210 475, 210 538`}
                  fill="none"
                  stroke={signal >= 0 ? "#34D399" : "#FB7185"}
                  strokeWidth={active ? 0.9 + mag * 2.0 : 0.5}
                  strokeOpacity={active ? 0.22 + mag * 0.65 : 0.05}
                  className={active && mag > 0.25 ? "animate-signal-flow" : ""}
                />
              );
            })}

            {/* 5 Mobile Input Neurons */}
            {[46, 128, 210, 292, 374].map((ix, idx) => {
              const liveVal = activePair?.neural_trace.input_neurons[idx]?.value ?? null;
              const ringColor =
                liveVal === null
                  ? "#0EA5E9"
                  : liveVal >= 0.75
                  ? "#34D399"
                  : liveVal >= 0.45
                  ? "#38BDF8"
                  : "#FB7185";
              const shortMob = ["Category", "Desc", "Colour", "Location", "Time"][idx];
              return (
                <g
                  key={`min-${idx}`}
                  className="cursor-pointer"
                  onClick={() =>
                    setPinnedNode((prev) =>
                      prev?.layer === "input" && prev.index === idx
                        ? null
                        : { layer: "input", index: idx }
                    )
                  }
                >
                  <circle
                    cx={ix}
                    cy={185}
                    r="28"
                    fill="#081124"
                    stroke={ringColor}
                    strokeWidth="2.2"
                  />
                  <text
                    x={ix}
                    y={180}
                    textAnchor="middle"
                    fill="#67E8F9"
                    fontSize="11"
                    fontWeight="600"
                    fontFamily="JetBrains Mono"
                  >
                    I{idx + 1}
                  </text>
                  <text
                    x={ix}
                    y={197}
                    textAnchor="middle"
                    fill="#F8FAFC"
                    fontSize="12"
                    fontWeight="600"
                    fontFamily="JetBrains Mono"
                  >
                    {liveVal !== null ? liveVal.toFixed(2) : "—"}
                  </text>
                  <text
                    x={ix}
                    y={232}
                    textAnchor="middle"
                    fill="#CBD5E1"
                    fontSize="11.5"
                    fontWeight="500"
                    fontFamily="Space Grotesk"
                  >
                    {shortMob}
                  </text>
                </g>
              );
            })}

            {/* 20 Mobile Hidden Neurons (2 rows of 10) */}
            <text
              x="210"
              y="308"
              textAnchor="middle"
              fill="#94A3B8"
              fontSize="11.5"
              fontFamily="JetBrains Mono"
            >
              HIDDEN LAYER (20 · TANH)
            </text>
            {Array.from({ length: 20 }, (_, idx) => {
              const hx = 42 + (idx % 10) * 37.3;
              const hy = idx < 10 ? 336 : 396;
              const liveH = activePair?.neural_trace.hidden_neurons[idx];
              const val = liveH ? liveH.contribution_to_logit : IDLE_WEIGHTS_HO[idx];
              const ringColor = val >= 0 ? "#34D399" : "#FB7185";
              return (
                <g
                  key={`mhid-${idx}`}
                  className="cursor-pointer"
                  onClick={() =>
                    setPinnedNode((prev) =>
                      prev?.layer === "hidden" && prev.index === idx
                        ? null
                        : { layer: "hidden", index: idx }
                    )
                  }
                >
                  <circle
                    cx={hx}
                    cy={hy}
                    r="13"
                    fill="#081124"
                    stroke={ringColor}
                    strokeWidth="1.8"
                  />
                  <text
                    x={hx}
                    y={hy + 3.5}
                    textAnchor="middle"
                    fill="#F1F5F9"
                    fontSize="9"
                    fontWeight="600"
                    fontFamily="JetBrains Mono"
                  >
                    H{idx + 1}
                  </text>
                </g>
              );
            })}

            {/* Mobile Output Sigmoid Ring */}
            <g
              className="cursor-pointer"
              onClick={() =>
                setPinnedNode((prev) =>
                  prev?.layer === "output" ? null : { layer: "output", index: 0 }
                )
              }
            >
              <circle
                cx="210"
                cy="624"
                r="80"
                fill="none"
                stroke={
                  outNeuron ? (outNeuron.notify ? "#34D399" : "#FB7185") : "#0EA5E9"
                }
                strokeOpacity="0.3"
                strokeWidth="2"
                className="animate-pulse-ring"
              />
              <circle
                cx="210"
                cy="624"
                r="68"
                fill="#070E1F"
                stroke="#1E3A5F"
                strokeWidth="4"
                filter="url(#nodeGlowMobile)"
              />
              {outNeuron && (
                <circle
                  cx="210"
                  cy="624"
                  r="68"
                  fill="none"
                  stroke={outNeuron.notify ? "#34D399" : "#FB7185"}
                  strokeWidth="5"
                  strokeDasharray={`${2 * Math.PI * 68 * outNeuron.probability} ${
                    2 * Math.PI * 68
                  }`}
                  strokeLinecap="round"
                  transform="rotate(-90 210 624)"
                />
              )}
              <text
                x="210"
                y="620"
                textAnchor="middle"
                fill="#F8FAFC"
                fontSize="24"
                fontWeight="700"
                fontFamily="JetBrains Mono"
              >
                {outNeuron ? `${outNeuron.likelihood_pct.toFixed(1)}%` : "READY"}
              </text>
              <text
                x="210"
                y="645"
                textAnchor="middle"
                fill={
                  outNeuron
                    ? outNeuron.notify
                      ? "#6EE7B7"
                      : "#FDA4AF"
                    : "#67E8F9"
                }
                fontSize="12"
                fontWeight="600"
                fontFamily="JetBrains Mono"
              >
                {outNeuron
                  ? outNeuron.notify
                    ? "NOTIFY · MATCH"
                    : "BELOW T=0.55"
                  : "SIGMOID · T=0.55"}
              </text>
            </g>
          </svg>

          {/* Desktop / Tablet Horizontal Neural Architecture (md+) */}
          <svg
            viewBox="0 0 1280 680"
            className="hidden md:block w-full h-auto max-h-[78svh] select-none"
          >
            <defs>
              <pattern
                id="obsidianGrid"
                width="28"
                height="28"
                patternUnits="userSpaceOnUse"
              >
                <circle cx="1.5" cy="1.5" r="0.9" fill="#1E293B" opacity="0.6" />
              </pattern>

              <radialGradient id="stageAura" cx="55%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#0EA5E9" stopOpacity="0.10" />
                <stop offset="60%" stopColor="#6366F1" stopOpacity="0.04" />
                <stop offset="100%" stopColor="#03060E" stopOpacity="0" />
              </radialGradient>

              <filter id="nodeGlow" x="-50%" y="-50%" width="200%" height="200%">
                <feGaussianBlur stdDeviation="5" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>

              <linearGradient id="synapsePos" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stopColor="#22D3EE" stopOpacity="0.85" />
                <stop offset="100%" stopColor="#34D399" stopOpacity="0.95" />
              </linearGradient>

              <linearGradient id="synapseNeg" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stopColor="#FB7185" stopOpacity="0.75" />
                <stop offset="100%" stopColor="#F43F5E" stopOpacity="0.9" />
              </linearGradient>
            </defs>

            <rect width="1280" height="680" fill="url(#obsidianGrid)" />
            <rect width="1280" height="680" fill="url(#stageAura)" />

            <text x={typoCenter.x} y="32" textAnchor="middle" fill="#94A3B8" fontSize="14" fontFamily="JetBrains Mono">
              STAGE 0 · TYPO NET
            </text>
            <text x="410" y="32" textAnchor="middle" fill="#94A3B8" fontSize="14" fontFamily="JetBrains Mono">
              INPUT LAYER (5)
            </text>
            <text x="750" y="28" textAnchor="middle" fill="#94A3B8" fontSize="14" fontFamily="JetBrains Mono">
              HIDDEN LAYER (20 · TANH)
            </text>
            <text x={outputPos.x} y="32" textAnchor="middle" fill="#94A3B8" fontSize="14" fontFamily="JetBrains Mono">
              OUTPUT (SIGMOID)
            </text>

            {/* Typo Net -> 5 Inputs edges */}
            {inputPositions.map((p, idx) => {
              const active = isTypoToInputActive(idx);
              const d = `M ${typoCenter.x + 72} ${typoCenter.y} C ${typoCenter.x + 150} ${typoCenter.y}, ${p.x - 140} ${p.y}, ${p.x - 32} ${p.y}`;
              return (
                <path
                  key={`ti-${idx}`}
                  d={d}
                  fill="none"
                  stroke="#38BDF8"
                  strokeWidth={active ? 1.8 : 0.7}
                  strokeOpacity={active ? 0.55 : 0.08}
                  className={active ? "animate-signal-flow" : ""}
                />
              );
            })}

            {/* 5 Inputs -> 20 Hidden synapses */}
            {hiddenPositions.map((hp, hIdx) =>
              inputPositions.map((ip, iIdx) => {
                const liveHidden = activePair?.neural_trace.hidden_neurons[hIdx];
                const liveInput = activePair?.neural_trace.input_neurons[iIdx];
                const w = liveHidden
                  ? liveHidden.incoming_weights[iIdx] * (liveInput?.value ?? 1)
                  : IDLE_WEIGHTS_IH[hIdx][iIdx];
                const active = isInputToHiddenActive(iIdx, hIdx);
                const mag = Math.min(1, Math.abs(w) / 1.5);
                const d = `M ${ip.x + 32} ${ip.y} C ${ip.x + 170} ${ip.y}, ${hp.x - 170} ${hp.y}, ${hp.x - 14} ${hp.y}`;
                return (
                  <path
                    key={`ih-${iIdx}-${hIdx}`}
                    d={d}
                    fill="none"
                    stroke={w >= 0 ? "url(#synapsePos)" : "url(#synapseNeg)"}
                    strokeWidth={active ? 0.65 + mag * 1.8 : 0.5}
                    strokeOpacity={active ? 0.14 + mag * 0.55 : 0.04}
                    className={active && mag > 0.35 ? "animate-signal-flow" : ""}
                  />
                );
              })
            )}

            {/* 20 Hidden -> Output synapses */}
            {hiddenPositions.map((hp, hIdx) => {
              const liveHidden = activePair?.neural_trace.hidden_neurons[hIdx];
              const signal = liveHidden
                ? liveHidden.contribution_to_logit
                : IDLE_WEIGHTS_HO[hIdx];
              const active = isHiddenToOutputActive(hIdx);
              const mag = Math.min(1, Math.abs(signal) / 2.0);
              const d = `M ${hp.x + 14} ${hp.y} C ${hp.x + 165} ${hp.y}, ${outputPos.x - 175} ${outputPos.y}, ${outputPos.x - 70} ${outputPos.y}`;
              return (
                <path
                  key={`ho-${hIdx}`}
                  d={d}
                  fill="none"
                  stroke={signal >= 0 ? "#34D399" : "#FB7185"}
                  strokeWidth={active ? 0.9 + mag * 2.8 : 0.6}
                  strokeOpacity={active ? 0.2 + mag * 0.68 : 0.05}
                  className={active && mag > 0.25 ? "animate-signal-flow" : ""}
                />
              );
            })}

            {/* Stage 0 Typo Neural Net Node */}
            <g
              role="button"
              aria-label="Expand Typo Net neural network"
              className="cursor-pointer"
              onMouseEnter={() => setHoveredNode({ layer: "typo", index: 0 })}
              onMouseLeave={() => setHoveredNode(null)}
              onClick={() => {
                setTypoExpanded(true);
                setHoveredNode(null);
                setPinnedNode(null);
              }}
            >
              <rect
                x={typoCenter.x - 72}
                y={typoCenter.y - 80}
                width={144}
                height={160}
                rx={20}
                fill="#070E1F"
                stroke={
                  focusNode?.layer === "typo" || typoCount > 0
                    ? "#22D3EE"
                    : "#1E3A5F"
                }
                strokeWidth={focusNode?.layer === "typo" ? 2.5 : 1.5}
                filter="url(#nodeGlow)"
              />
              {[-32, -16, 0, 16, 32].map((dy, k) => (
                <circle key={`tl-${k}`} cx={typoCenter.x - 38} cy={typoCenter.y + dy - 16} r="3.5" fill="#38BDF8" opacity="0.85" />
              ))}
              {[-24, 0, 24].map((dy, k) => (
                <circle key={`tm-${k}`} cx={typoCenter.x} cy={typoCenter.y + dy - 16} r="4.2" fill="#818CF8" opacity="0.9" />
              ))}
              {[-18, 18].map((dy, k) => (
                <circle key={`tr-${k}`} cx={typoCenter.x + 38} cy={typoCenter.y + dy - 16} r="4" fill="#34D399" opacity="0.9" />
              ))}
              <text
                x={typoCenter.x}
                y={typoCenter.y + 42}
                textAnchor="middle"
                fill="#F1F5F9"
                fontSize="14"
                fontWeight="600"
                fontFamily="Space Grotesk"
              >
                Typo Net
              </text>
              <text
                x={typoCenter.x}
                y={typoCenter.y + 62}
                textAnchor="middle"
                fill="#67E8F9"
                fontSize="12"
                fontFamily="JetBrains Mono"
              >
                {activePair
                  ? typoCount > 0 && typoTraces[0]
                    ? `${typoCount} fixed · ${typoTraces[0].neural_trace.output_neuron.likelihood_pct.toFixed(1)}%`
                    : typoTraces[0]
                    ? `clean · ${typoTraces[0].neural_trace.output_neuron.likelihood_pct.toFixed(1)}%`
                    : "clean"
                  : "tap to inspect"}
              </text>
            </g>

            {/* 5 Input Neurons */}
            {inputPositions.map((pos, idx) => {
              const selected =
                focusNode?.layer === "input" && focusNode.index === idx;
              const liveVal =
                activePair?.neural_trace.input_neurons[idx]?.value ?? null;
              const ringColor =
                liveVal === null
                  ? "#0EA5E9"
                  : liveVal >= 0.75
                  ? "#34D399"
                  : liveVal >= 0.45
                  ? "#38BDF8"
                  : "#FB7185";

              return (
                <g
                  key={`in-${idx}`}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoveredNode({ layer: "input", index: idx })}
                  onMouseLeave={() => setHoveredNode(null)}
                  onClick={() =>
                    setPinnedNode((prev) =>
                      prev?.layer === "input" && prev.index === idx
                        ? null
                        : { layer: "input", index: idx }
                    )
                  }
                >
                  <text
                    x={pos.x}
                    y={pos.y - 40}
                    textAnchor="middle"
                    fill="#E2E8F0"
                    fontSize="14.5"
                    fontWeight="600"
                    fontFamily="Space Grotesk"
                  >
                    {INPUT_LABELS[idx]}
                  </text>
                  <circle
                    cx={pos.x}
                    cy={pos.y}
                    r={selected ? 35 : 31}
                    fill="#081124"
                    stroke={ringColor}
                    strokeWidth={selected ? 3 : 2.2}
                    filter={selected ? "url(#nodeGlow)" : undefined}
                  />
                  <circle
                    cx={pos.x}
                    cy={pos.y}
                    r="24"
                    fill="none"
                    stroke="#1E293B"
                    strokeWidth="2"
                  />
                  <text
                    x={pos.x}
                    y={pos.y - 4}
                    textAnchor="middle"
                    fill="#67E8F9"
                    fontSize="12"
                    fontWeight="600"
                    fontFamily="JetBrains Mono"
                  >
                    I{idx + 1}
                  </text>
                  <text
                    x={pos.x}
                    y={pos.y + 14}
                    textAnchor="middle"
                    fill="#F8FAFC"
                    fontSize="13.5"
                    fontWeight="600"
                    fontFamily="JetBrains Mono"
                  >
                    {liveVal !== null ? liveVal.toFixed(2) : "—"}
                  </text>
                </g>
              );
            })}

            {/* 20 Hidden Neurons */}
            {hiddenPositions.map((pos, idx) => {
              const selected =
                focusNode?.layer === "hidden" && focusNode.index === idx;
              const liveHidden = activePair?.neural_trace.hidden_neurons[idx];
              const val = liveHidden
                ? liveHidden.contribution_to_logit
                : IDLE_WEIGHTS_HO[idx];
              const ringColor = val >= 0 ? "#34D399" : "#FB7185";
              return (
                <g
                  key={`hid-${idx}`}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoveredNode({ layer: "hidden", index: idx })}
                  onMouseLeave={() => setHoveredNode(null)}
                  onClick={() =>
                    setPinnedNode((prev) =>
                      prev?.layer === "hidden" && prev.index === idx
                        ? null
                        : { layer: "hidden", index: idx }
                    )
                  }
                >
                  <circle
                    cx={pos.x}
                    cy={pos.y}
                    r={selected ? 14.5 : 12}
                    fill="#081124"
                    stroke={ringColor}
                    strokeWidth={selected ? 2.8 : 1.7}
                    filter={selected ? "url(#nodeGlow)" : undefined}
                  />
                  <text
                    x={pos.x}
                    y={pos.y + 3.5}
                    textAnchor="middle"
                    fill="#F1F5F9"
                    fontSize="9.5"
                    fontWeight="600"
                    fontFamily="JetBrains Mono"
                  >
                    H{idx + 1}
                  </text>
                </g>
              );
            })}

            {/* 1 Output Sigmoid Neuron */}
            <g
              className="cursor-pointer"
              onMouseEnter={() => setHoveredNode({ layer: "output", index: 0 })}
              onMouseLeave={() => setHoveredNode(null)}
              onClick={() =>
                setPinnedNode((prev) =>
                  prev?.layer === "output" ? null : { layer: "output", index: 0 }
                )
              }
            >
              <circle
                cx={outputPos.x}
                cy={outputPos.y}
                r="84"
                fill="none"
                stroke={
                  outNeuron ? (outNeuron.notify ? "#34D399" : "#FB7185") : "#0EA5E9"
                }
                strokeOpacity="0.3"
                strokeWidth="1.5"
                className="animate-pulse-ring"
              />
              <circle
                cx={outputPos.x}
                cy={outputPos.y}
                r="70"
                fill="#070E1F"
                stroke={focusNode?.layer === "output" ? "#22D3EE" : "#1E3A5F"}
                strokeWidth="4"
                filter="url(#nodeGlow)"
              />
              {outNeuron && (
                <circle
                  cx={outputPos.x}
                  cy={outputPos.y}
                  r="70"
                  fill="none"
                  stroke={outNeuron.notify ? "#34D399" : "#FB7185"}
                  strokeWidth="5"
                  strokeDasharray={`${2 * Math.PI * 70 * outNeuron.probability} ${
                    2 * Math.PI * 70
                  }`}
                  strokeLinecap="round"
                  transform={`rotate(-90 ${outputPos.x} ${outputPos.y})`}
                />
              )}
              <text
                x={outputPos.x}
                y={outputPos.y - 4}
                textAnchor="middle"
                fill="#F8FAFC"
                fontSize="24"
                fontWeight="700"
                fontFamily="JetBrains Mono"
              >
                {outNeuron ? `${outNeuron.likelihood_pct.toFixed(1)}%` : "READY"}
              </text>
              <text
                x={outputPos.x}
                y={outputPos.y + 21}
                textAnchor="middle"
                fill={
                  outNeuron
                    ? outNeuron.notify
                      ? "#6EE7B7"
                      : "#FDA4AF"
                    : "#67E8F9"
                }
                fontSize="12"
                fontWeight="600"
                fontFamily="JetBrains Mono"
              >
                {outNeuron
                  ? outNeuron.notify
                    ? "NOTIFY · MATCH"
                    : "BELOW T=0.55"
                  : "SIGMOID · T=0.55"}
              </text>
            </g>
          </svg>

          {focusSummary && (
            <div className="pointer-events-none absolute bottom-10 left-1/2 -translate-x-1/2 max-w-2xl w-[94%] sm:w-[90%] rounded-2xl border border-cyan-500/35 bg-[#070D1C]/92 backdrop-blur-xl px-4 sm:px-6 py-4 shadow-[0_0_40px_rgba(34,211,238,0.14)]">
              <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1.5 mb-1.5">
                <span className="text-sm sm:text-base font-display font-semibold text-slate-100">
                  {focusSummary.title}
                </span>
                <span className="text-xs sm:text-sm font-mono text-cyan-300">
                  {focusSummary.spec}
                </span>
              </div>
              <p className="text-xs sm:text-sm text-slate-300 leading-relaxed">
                {focusSummary.detail}
              </p>
            </div>
          )}
        </div>
        )}

        <a
          href="#run-data"
          className="relative z-10 flex items-center justify-center gap-2 pb-5 px-4 text-xs sm:text-sm font-mono text-slate-400 hover:text-cyan-300 transition"
        >
          <span>
            {typoExpanded
              ? "Scroll for Typo Net Output"
              : "Scroll for Reported Pair Run Data"}
          </span>
          <ChevronDown className="h-4 w-4 animate-bounce shrink-0" />
        </a>
      </section>

      {/* SCREEN 2 (BELOW THE FOLD): ONLY RUN DATA FOR USER-REPORTED LOST & FOUND ITEMS */}
      {typoExpanded ? (
        <TypoRunDataSection
          traces={typoTraces}
          activeTrace={activeTypoTrace}
          onSelectTrace={setSelectedTypoTraceId}
          onCollapseTypo={() => {
            setTypoExpanded(false);
            setHoveredNode(null);
            setPinnedNode(null);
          }}
        />
      ) : (
      <section
        id="run-data"
        className="mx-auto max-w-6xl px-4 sm:px-6 py-12 sm:py-16 space-y-8 border-t border-slate-800/80"
      >
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div>
            <p className="text-xs sm:text-sm font-mono uppercase tracking-widest text-cyan-400 mb-1">
              Reported Pairs Telemetry
            </p>
            <h2 className="text-2xl sm:text-3xl font-display font-semibold text-slate-100">
              Run Data from Submitted Reports
            </h2>
          </div>
          <div className="text-sm font-mono text-slate-300">
            Lost: {lostCount} · Found: {foundCount} · Pairs: {pairRuns.length}
          </div>
        </div>

        {pairRuns.length === 0 ? (
          <div className="rounded-2xl border border-slate-800 bg-[#080E1E] p-6 sm:p-8 text-center space-y-2">
            <p className="text-base font-medium text-slate-200">
              No Lost & Found pairs reported yet.
            </p>
            <p className="text-sm text-slate-300">
              Submit at least one Lost sentence and one Found sentence on{" "}
              <code className="text-cyan-300">/</code> to inspect run data here.
            </p>
          </div>
        ) : (
          <div className="space-y-5">
            {pairRuns.map((pair) => {
              const isSelected = activePair?.id === pair.id;
              const out = pair.neural_trace.output_neuron;
              const fixes = [
                ...pair.typo_corrections.lost,
                ...pair.typo_corrections.found,
              ];

              return (
                <div
                  key={pair.id}
                  onClick={() => setSelectedPairId(pair.id)}
                  className={`rounded-2xl border p-4 sm:p-6 transition cursor-pointer ${
                    isSelected
                      ? "border-cyan-400/60 bg-[#091329]"
                      : "border-slate-800 bg-[#070C1A] hover:border-slate-700"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                    <div className="flex flex-wrap items-center gap-3">
                      {out.notify ? (
                        <span className="inline-flex items-center gap-1.5 text-xs sm:text-sm font-mono uppercase tracking-wider px-3 py-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 text-emerald-300">
                          <CheckCircle2 className="h-4 w-4" />
                          Notify Promising Match
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 text-xs sm:text-sm font-mono uppercase tracking-wider px-3 py-1 rounded-full border border-rose-500/35 bg-rose-500/10 text-rose-300">
                          <XCircle className="h-4 w-4" />
                          Below Threshold
                        </span>
                      )}
                      <span className="text-xs sm:text-sm font-mono text-slate-300">
                        logit {out.logit >= 0 ? "+" : ""}
                        {out.logit.toFixed(2)}
                      </span>
                    </div>

                    <span className="text-xl sm:text-2xl font-mono font-bold text-slate-100">
                      {out.likelihood_pct.toFixed(2)}%
                    </span>
                  </div>

                  {fixes.length > 0 && (
                    <div className="mb-4 flex flex-wrap items-center gap-2 text-xs sm:text-sm font-mono">
                      <span className="text-cyan-300">Typo Net fixes:</span>
                      {fixes.map((f, i) => (
                        <span
                          key={i}
                          className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1"
                        >
                          <span className="text-rose-300 line-through">{f.from}</span>
                          <ArrowRight className="h-3.5 w-3.5 text-slate-400" />
                          <span className="text-emerald-300">{f.to}</span>
                          <span className="text-cyan-300">
                            {(f.confidence * 100).toFixed(1)}%
                          </span>
                        </span>
                      ))}
                    </div>
                  )}

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-5 text-sm sm:text-base">
                    <div className="rounded-xl border border-slate-800/90 bg-[#040812] p-4 space-y-2">
                      <div className="text-xs font-mono uppercase tracking-wider text-rose-400">
                        Lost ({pair.lost.createdAt})
                      </div>
                      <p className="text-slate-100 break-words leading-relaxed">
                        {pair.lost.sentence}
                      </p>
                      <div className="flex flex-wrap gap-2 pt-1 text-xs sm:text-sm font-mono text-slate-300">
                        <span className="px-2.5 py-1 rounded bg-slate-900 text-cyan-300">
                          cat: {pair.normalized_lost.category || "—"}
                        </span>
                        <span className="px-2.5 py-1 rounded bg-slate-900">
                          col: {pair.normalized_lost.colour || "—"}
                        </span>
                        <span className="px-2.5 py-1 rounded bg-slate-900">
                          loc: {pair.normalized_lost.location || "—"}
                        </span>
                      </div>
                    </div>

                    <div className="rounded-xl border border-slate-800/90 bg-[#040812] p-4 space-y-2">
                      <div className="text-xs font-mono uppercase tracking-wider text-emerald-400">
                        Found ({pair.found.createdAt})
                      </div>
                      <p className="text-slate-100 break-words leading-relaxed">
                        {pair.found.sentence}
                      </p>
                      <div className="flex flex-wrap gap-2 pt-1 text-xs sm:text-sm font-mono text-slate-300">
                        <span className="px-2.5 py-1 rounded bg-slate-900 text-cyan-300">
                          cat: {pair.normalized_found.category || "—"}
                        </span>
                        <span className="px-2.5 py-1 rounded bg-slate-900">
                          col: {pair.normalized_found.colour || "—"}
                        </span>
                        <span className="px-2.5 py-1 rounded bg-slate-900">
                          loc: {pair.normalized_found.location || "—"}
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
                    {pair.feature_breakdown.map((feat, i) => (
                      <div
                        key={feat.name}
                        className="rounded-xl border border-slate-800 bg-[#040812] px-4 py-3 font-mono"
                      >
                        <div className="text-xs sm:text-sm text-slate-300 font-medium">
                          I{i + 1} · {INPUT_LABELS[i]}
                        </div>
                        <div
                          className={`text-lg sm:text-xl font-bold mt-1 ${
                            feat.value >= 0.75
                              ? "text-emerald-300"
                              : feat.value >= 0.45
                              ? "text-cyan-300"
                              : "text-rose-300"
                          }`}
                        >
                          {(feat.value * 100).toFixed(1)}%
                        </div>
                        <div className="text-xs sm:text-sm text-slate-300 mt-1.5 leading-snug break-words">
                          {feat.reason}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
      )}
    </div>
  );
}
