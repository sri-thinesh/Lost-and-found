import { useMemo, useState } from "react";
import type { TypoEvaluationRecord } from "../types/lostFound";

interface TypoNeuralHeroProps {
  traces: TypoEvaluationRecord[];
  activeTrace: TypoEvaluationRecord | null;
  onSelectTrace: (traceId: string) => void;
}

type TypoFocusNode =
  | { layer: "input"; index: number }
  | { layer: "hidden"; index: number }
  | { layer: "output"; index: number };

const TYPO_GROUP_LABELS = [
  "N-Gram 0–15",
  "N-Gram 16–31",
  "N-Gram 32–47",
  "N-Gram 48–63",
  "N-Gram 64–79",
  "N-Gram 80–95",
  "First Letter (A–Z)",
  "Length & Ending",
];

const TYPO_GROUP_SHORT = [
  "NG 0-15",
  "NG 16-31",
  "NG 32-47",
  "NG 48-63",
  "NG 64-79",
  "NG 80-95",
  "1st Ltr",
  "Len+End",
];

const IDLE_TYPO_IH: number[][] = Array.from({ length: 64 }, (_, h) =>
  Array.from({ length: 8 }, (_, g) =>
    Number(Math.sin((h + 1) * 1.41 + (g + 1) * 2.17).toFixed(3))
  )
);

const IDLE_TYPO_HO: number[] = Array.from({ length: 64 }, (_, h) =>
  Number(Math.cos((h + 1) * 1.19).toFixed(3))
);

export function TypoNeuralHero({
  traces,
  activeTrace,
  onSelectTrace,
}: TypoNeuralHeroProps) {
  const [hoveredNode, setHoveredNode] = useState<TypoFocusNode | null>(null);
  const [pinnedNode, setPinnedNode] = useState<TypoFocusNode | null>(null);
  const focusNode = hoveredNode ?? pinnedNode;

  const trace = activeTrace?.neural_trace ?? null;
  const inputGroups = trace?.input_groups ?? [];
  const hiddenNeurons = trace?.hidden_neurons ?? [];
  const outNeuron = trace?.output_neuron ?? null;
  const topPreds = trace?.top_predictions ?? [];

  // Desktop SVG geometry (1280 x 680)
  const inputPositions = TYPO_GROUP_LABELS.map((_, idx) => ({
    x: 245,
    y: 86 + idx * 75,
  }));
  const hiddenPositions = Array.from({ length: 64 }, (_, idx) => {
    const col = idx % 4;
    const row = Math.floor(idx / 4);
    return {
      x: 540 + col * 80,
      y: 74 + row * 37,
    };
  });
  const outputPos = { x: 1085, y: 215 };

  // Mobile SVG geometry (420 x 740)
  const mobInputPositions = Array.from({ length: 8 }, (_, idx) => ({
    x: 60 + (idx % 4) * 100,
    y: idx < 4 ? 62 : 132,
  }));
  const mobHiddenPositions = Array.from({ length: 64 }, (_, idx) => ({
    x: 46 + (idx % 8) * 46.8,
    y: 224 + Math.floor(idx / 8) * 34,
  }));

  function isGroupToHiddenActive(gIdx: number, hIdx: number): boolean {
    if (!focusNode) return false;
    if (focusNode.layer === "input") return focusNode.index === gIdx;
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
    if (focusNode.layer === "input") {
      const g = inputGroups[focusNode.index];
      if (g) {
        return {
          title: `Typo Input G${g.index + 1} · ${g.name} (dims ${g.dim_range})`,
          spec: `Value: ${g.value.toFixed(4)} · dP/dx: ${
            g.sensitivity_dP_dx >= 0 ? "+" : ""
          }${g.sensitivity_dP_dx.toFixed(3)}`,
          detail: g.reason,
        };
      }
      return {
        title: `Typo Input G${focusNode.index + 1} · ${TYPO_GROUP_LABELS[focusNode.index]}`,
        spec: "Part of 128-dim L2-normalized word encoding",
        detail:
          "Encodes character unigrams, bigrams, trigrams, first letter (A–Z), word length, and ending cue.",
      };
    }
    if (focusNode.layer === "hidden") {
      const h = hiddenNeurons[focusNode.index];
      if (h) {
        return {
          title: `Typo Hidden H${h.index + 1} (tanh)`,
          spec: `a=${h.activation >= 0 ? "+" : ""}${h.activation.toFixed(3)} · W2=${
            h.output_weight >= 0 ? "+" : ""
          }${h.output_weight.toFixed(3)} · contrib=${
            h.contribution_to_logit >= 0 ? "+" : ""
          }${h.contribution_to_logit.toFixed(3)}`,
          detail: `bias=${h.bias.toFixed(3)} · mean W1(G1..G8)=[${h.incoming_group_weights
            .map((w) => w.toFixed(2))
            .join(", ")}]`,
        };
      }
      const wOut = IDLE_TYPO_HO[focusNode.index];
      return {
        title: `Typo Hidden H${focusNode.index + 1} (tanh)`,
        spec: `Activation: tanh · Structural W2: ${wOut >= 0 ? "+" : ""}${wOut.toFixed(3)}`,
        detail: "Combines the 128 character & positional dims to vote across K=126 canonical words.",
      };
    }
    if (focusNode.layer === "output") {
      const cand = topPreds[focusNode.index];
      if (cand && outNeuron && activeTrace) {
        return {
          title: `Typo Output #${focusNode.index + 1} · "${cand.word}" (Softmax K=${outNeuron.num_classes})`,
          spec: `Confidence: ${cand.confidence_pct.toFixed(2)}% · Logit: ${
            cand.logit >= 0 ? "+" : ""
          }${cand.logit.toFixed(3)} · Bias: ${cand.bias.toFixed(3)}`,
          detail:
            focusNode.index === 0
              ? `${activeTrace.gate_reason}`
              : `Competing softmax class rank #${focusNode.index + 1} vs top "${outNeuron.target_word}" (${outNeuron.likelihood_pct.toFixed(2)}%).`,
        };
      }
      return {
        title: "Typo Output Layer · Softmax Gate (K=126)",
        spec: "Safety Threshold: 0.75 (75%) + First-Letter + Keyboard Distance <= 0.42",
        detail: "Submit a Lost + Found pair on / to inspect live Typo Net token activations & probabilities.",
      };
    }
    return null;
  }, [focusNode, inputGroups, hiddenNeurons, topPreds, outNeuron, activeTrace]);

  const statusStroke =
    !activeTrace
      ? "#0EA5E9"
      : activeTrace.gate_status === "corrected"
      ? "#34D399"
      : activeTrace.gate_status === "verified_clean"
      ? "#38BDF8"
      : "#FB7185";

  return (
    <div className="relative flex-1 flex flex-col items-center justify-center px-2 sm:px-8 py-2 sm:py-3">
      {traces.length > 0 && (
        <div className="relative z-10 mb-2 flex flex-wrap items-center justify-center gap-2 px-2">
          <span className="text-xs font-mono text-slate-400">Token inspected:</span>
          {traces.map((item) => {
            const selected = activeTrace?.id === item.id;
            const predWord = item.neural_trace.output_neuron.target_word;
            const pct = item.neural_trace.output_neuron.likelihood_pct.toFixed(1);
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectTrace(item.id);
                  setPinnedNode(null);
                  setHoveredNode(null);
                }}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-mono transition cursor-pointer ${
                  selected
                    ? "border-cyan-400 bg-cyan-500/15 text-cyan-200"
                    : "border-slate-700 bg-[#080E1E]/90 text-slate-300 hover:border-cyan-400/50"
                }`}
              >
                <span className="uppercase text-[10px] text-slate-400">{item.side}</span>
                <span className="text-slate-100 font-semibold">{item.token}</span>
                <span className="text-cyan-300">→ {predWord}</span>
                <span className="text-emerald-300">{pct}%</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Mobile Vertical 128 -> 64 -> 126 SVG (< md) */}
      <svg
        viewBox="0 0 420 740"
        className="block md:hidden w-full h-auto max-h-[76svh] select-none"
      >
        <defs>
          <pattern
            id="obsidianGridTypoMobile"
            width="22"
            height="22"
            patternUnits="userSpaceOnUse"
          >
            <circle cx="1.5" cy="1.5" r="0.9" fill="#1E293B" opacity="0.6" />
          </pattern>
          <filter id="nodeGlowTypoMobile" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="4" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        <rect width="420" height="740" fill="url(#obsidianGridTypoMobile)" />

        <text
          x="210"
          y="24"
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="11.5"
          fontFamily="JetBrains Mono"
        >
          INPUT LAYER (128 · 8 FEATURE GROUPS)
        </text>

        {/* Synapses: Groups -> 64 Hidden (sampled or focused on mobile) */}
        {mobHiddenPositions.map((hp, hIdx) =>
          mobInputPositions.map((ip, gIdx) => {
            const focused = isGroupToHiddenActive(gIdx, hIdx);
            if (!focused && hIdx % 2 === 1) return null;
            const liveH = hiddenNeurons[hIdx];
            const liveG = inputGroups[gIdx];
            const w = liveH
              ? liveH.incoming_group_weights[gIdx] * ((liveG?.value ?? 0) + 0.15)
              : IDLE_TYPO_IH[hIdx][gIdx];
            const mag = Math.min(1, Math.abs(w) / 0.6);
            return (
              <path
                key={`mtih-${gIdx}-${hIdx}`}
                d={`M ${ip.x} ${ip.y + 20} C ${ip.x} ${ip.y + 52}, ${hp.x} ${hp.y - 38}, ${hp.x} ${hp.y - 11}`}
                fill="none"
                stroke={w >= 0 ? "#22D3EE" : "#FB7185"}
                strokeWidth={focused ? 1.4 : 0.55}
                strokeOpacity={focused ? 0.55 : focusNode ? 0.03 : 0.08 + mag * 0.12}
              />
            );
          })
        )}

        {/* Synapses: 64 Hidden -> Softmax Ring (mobile) */}
        {mobHiddenPositions.map((hp, hIdx) => {
          const liveH = hiddenNeurons[hIdx];
          const signal = liveH ? liveH.contribution_to_logit : IDLE_TYPO_HO[hIdx];
          const active = isHiddenToOutputActive(hIdx);
          const mag = Math.min(1, Math.abs(signal) / 1.5);
          return (
            <path
              key={`mtho-${hIdx}`}
              d={`M ${hp.x} ${hp.y + 11} C ${hp.x} ${hp.y + 50}, 210 490, 210 524`}
              fill="none"
              stroke={signal >= 0 ? "#34D399" : "#FB7185"}
              strokeWidth={active ? 0.75 + mag * 1.8 : 0.4}
              strokeOpacity={active ? 0.15 + mag * 0.55 : 0.04}
            />
          );
        })}

        {/* 8 Mobile Input Group Nodes */}
        {mobInputPositions.map((pos, gIdx) => {
          const val = inputGroups[gIdx]?.value ?? null;
          const selected = focusNode?.layer === "input" && focusNode.index === gIdx;
          const ringColor =
            val === null
              ? "#0EA5E9"
              : val >= 0.45
              ? "#34D399"
              : val >= 0.18
              ? "#38BDF8"
              : "#64748B";
          return (
            <g
              key={`mtin-${gIdx}`}
              className="cursor-pointer"
              onClick={() =>
                setPinnedNode((prev) =>
                  prev?.layer === "input" && prev.index === gIdx
                    ? null
                    : { layer: "input", index: gIdx }
                )
              }
            >
              <circle
                cx={pos.x}
                cy={pos.y}
                r={selected ? 23 : 20}
                fill="#081124"
                stroke={ringColor}
                strokeWidth={selected ? 2.6 : 1.8}
              />
              <text
                x={pos.x}
                y={pos.y - 3}
                textAnchor="middle"
                fill="#67E8F9"
                fontSize="10"
                fontWeight="600"
                fontFamily="JetBrains Mono"
              >
                G{gIdx + 1}
              </text>
              <text
                x={pos.x}
                y={pos.y + 11}
                textAnchor="middle"
                fill="#F8FAFC"
                fontSize="10.5"
                fontWeight="600"
                fontFamily="JetBrains Mono"
              >
                {val !== null ? val.toFixed(2) : "—"}
              </text>
              <text
                x={pos.x}
                y={pos.y + 32}
                textAnchor="middle"
                fill="#CBD5E1"
                fontSize="9.5"
                fontFamily="Space Grotesk"
              >
                {TYPO_GROUP_SHORT[gIdx]}
              </text>
            </g>
          );
        })}

        <text
          x="210"
          y="198"
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="11.5"
          fontFamily="JetBrains Mono"
        >
          HIDDEN LAYER (64 · TANH)
        </text>

        {/* 64 Mobile Hidden Neurons (8 x 8) */}
        {mobHiddenPositions.map((pos, idx) => {
          const selected = focusNode?.layer === "hidden" && focusNode.index === idx;
          const liveH = hiddenNeurons[idx];
          const val = liveH ? liveH.contribution_to_logit : IDLE_TYPO_HO[idx];
          const ringColor = val >= 0 ? "#34D399" : "#FB7185";
          return (
            <g
              key={`mth-${idx}`}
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
                cx={pos.x}
                cy={pos.y}
                r={selected ? 13 : 11}
                fill="#081124"
                stroke={ringColor}
                strokeWidth={selected ? 2.4 : 1.5}
              />
              <text
                x={pos.x}
                y={pos.y + 3}
                textAnchor="middle"
                fill="#F1F5F9"
                fontSize="8"
                fontWeight="600"
                fontFamily="JetBrains Mono"
              >
                H{idx + 1}
              </text>
            </g>
          );
        })}

        {/* Mobile Output Softmax Ring */}
        <g
          className="cursor-pointer"
          onClick={() =>
            setPinnedNode((prev) =>
              prev?.layer === "output" && prev.index === 0
                ? null
                : { layer: "output", index: 0 }
            )
          }
        >
          <circle
            cx="210"
            cy="592"
            r="76"
            fill="none"
            stroke={statusStroke}
            strokeOpacity="0.3"
            strokeWidth="2"
            className="animate-pulse-ring"
          />
          <circle
            cx="210"
            cy="592"
            r="64"
            fill="#070E1F"
            stroke="#1E3A5F"
            strokeWidth="4"
            filter="url(#nodeGlowTypoMobile)"
          />
          {outNeuron && (
            <circle
              cx="210"
              cy="592"
              r="64"
              fill="none"
              stroke={statusStroke}
              strokeWidth="5"
              strokeDasharray={`${2 * Math.PI * 64 * outNeuron.probability} ${
                2 * Math.PI * 64
              }`}
              strokeLinecap="round"
              transform="rotate(-90 210 592)"
            />
          )}
          <text
            x="210"
            y="588"
            textAnchor="middle"
            fill="#F8FAFC"
            fontSize="22"
            fontWeight="700"
            fontFamily="JetBrains Mono"
          >
            {outNeuron ? `${outNeuron.likelihood_pct.toFixed(1)}%` : "READY"}
          </text>
          <text
            x="210"
            y="612"
            textAnchor="middle"
            fill="#67E8F9"
            fontSize="11.5"
            fontWeight="600"
            fontFamily="JetBrains Mono"
          >
            {outNeuron ? `→ ${outNeuron.target_word}` : "SOFTMAX · K=126"}
          </text>
        </g>

        {topPreds.length > 0 && (
          <text
            x="210"
            y="694"
            textAnchor="middle"
            fill="#94A3B8"
            fontSize="11"
            fontFamily="JetBrains Mono"
          >
            {topPreds
              .slice(0, 3)
              .map((p, i) => `#${i + 1} ${p.word} ${p.confidence_pct.toFixed(1)}%`)
              .join(" · ")}
          </text>
        )}
      </svg>

      {/* Desktop / Tablet Horizontal 128 -> 64 -> 126 SVG (md+) */}
      <svg
        viewBox="0 0 1280 680"
        className="hidden md:block w-full h-auto max-h-[75svh] select-none"
      >
        <defs>
          <pattern
            id="obsidianGridTypo"
            width="28"
            height="28"
            patternUnits="userSpaceOnUse"
          >
            <circle cx="1.5" cy="1.5" r="0.9" fill="#1E293B" opacity="0.6" />
          </pattern>
          <radialGradient id="stageAuraTypo" cx="55%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#0EA5E9" stopOpacity="0.10" />
            <stop offset="60%" stopColor="#6366F1" stopOpacity="0.04" />
            <stop offset="100%" stopColor="#03060E" stopOpacity="0" />
          </radialGradient>
          <filter id="nodeGlowTypo" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="5" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
          <linearGradient id="synapsePosTypo" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#22D3EE" stopOpacity="0.85" />
            <stop offset="100%" stopColor="#34D399" stopOpacity="0.95" />
          </linearGradient>
          <linearGradient id="synapseNegTypo" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#FB7185" stopOpacity="0.75" />
            <stop offset="100%" stopColor="#F43F5E" stopOpacity="0.9" />
          </linearGradient>
        </defs>

        <rect width="1280" height="680" fill="url(#obsidianGridTypo)" />
        <rect width="1280" height="680" fill="url(#stageAuraTypo)" />

        <text
          x="245"
          y="30"
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="14"
          fontFamily="JetBrains Mono"
        >
          INPUT LAYER (128 · 8 GROUPS)
        </text>
        <text
          x="660"
          y="28"
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="14"
          fontFamily="JetBrains Mono"
        >
          HIDDEN LAYER (64 · TANH)
        </text>
        <text
          x={outputPos.x}
          y="30"
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="14"
          fontFamily="JetBrains Mono"
        >
          OUTPUT (126 · SOFTMAX)
        </text>

        {/* 8 Input Groups -> 64 Hidden synapses */}
        {hiddenPositions.map((hp, hIdx) =>
          inputPositions.map((ip, gIdx) => {
            const focused = isGroupToHiddenActive(gIdx, hIdx);
            const liveH = hiddenNeurons[hIdx];
            const liveG = inputGroups[gIdx];
            const w = liveH
              ? liveH.incoming_group_weights[gIdx] * ((liveG?.value ?? 0) + 0.15)
              : IDLE_TYPO_IH[hIdx][gIdx];
            const mag = Math.min(1, Math.abs(w) / 0.6);

            if (!focused && focusNode) {
              if (hIdx % 4 !== 0) return null;
            } else if (!focused && mag < 0.22 && hIdx % 2 === 1) {
              return null;
            }

            const d = `M ${ip.x + 22} ${ip.y} C ${ip.x + 135} ${ip.y}, ${hp.x - 135} ${hp.y}, ${hp.x - 12} ${hp.y}`;
            return (
              <path
                key={`tih-${gIdx}-${hIdx}`}
                d={d}
                fill="none"
                stroke={w >= 0 ? "url(#synapsePosTypo)" : "url(#synapseNegTypo)"}
                strokeWidth={focused ? 0.8 + mag * 1.8 : 0.6 + mag * 0.9}
                strokeOpacity={focused ? 0.22 + mag * 0.62 : focusNode ? 0.025 : 0.07 + mag * 0.14}
                className={focused && mag > 0.25 ? "animate-signal-flow" : ""}
              />
            );
          })
        )}

        {/* 64 Hidden -> Softmax Output Ring synapses */}
        {hiddenPositions.map((hp, hIdx) => {
          const liveH = hiddenNeurons[hIdx];
          const signal = liveH ? liveH.contribution_to_logit : IDLE_TYPO_HO[hIdx];
          const active = isHiddenToOutputActive(hIdx);
          const mag = Math.min(1, Math.abs(signal) / 1.5);
          const d = `M ${hp.x + 12} ${hp.y} C ${hp.x + 120} ${hp.y}, ${outputPos.x - 140} ${outputPos.y}, ${outputPos.x - 70} ${outputPos.y}`;
          return (
            <path
              key={`tho-${hIdx}`}
              d={d}
              fill="none"
              stroke={signal >= 0 ? "#34D399" : "#FB7185"}
              strokeWidth={active ? 0.8 + mag * 2.4 : 0.5}
              strokeOpacity={active ? 0.16 + mag * 0.58 : 0.04}
              className={active && mag > 0.28 ? "animate-signal-flow" : ""}
            />
          );
        })}

        {/* 8 Input Feature Groups */}
        {inputPositions.map((pos, idx) => {
          const selected = focusNode?.layer === "input" && focusNode.index === idx;
          const liveVal = inputGroups[idx]?.value ?? null;
          const ringColor =
            liveVal === null
              ? "#0EA5E9"
              : liveVal >= 0.45
              ? "#34D399"
              : liveVal >= 0.18
              ? "#38BDF8"
              : "#64748B";

          return (
            <g
              key={`tin-${idx}`}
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
                x={pos.x - 36}
                y={pos.y + 5}
                textAnchor="end"
                fill="#E2E8F0"
                fontSize="13.5"
                fontWeight="600"
                fontFamily="Space Grotesk"
              >
                {TYPO_GROUP_LABELS[idx]}
              </text>
              <circle
                cx={pos.x}
                cy={pos.y}
                r={selected ? 27 : 23}
                fill="#081124"
                stroke={ringColor}
                strokeWidth={selected ? 2.8 : 2}
                filter={selected ? "url(#nodeGlowTypo)" : undefined}
              />
              <text
                x={pos.x}
                y={pos.y - 3}
                textAnchor="middle"
                fill="#67E8F9"
                fontSize="10.5"
                fontWeight="600"
                fontFamily="JetBrains Mono"
              >
                G{idx + 1}
              </text>
              <text
                x={pos.x}
                y={pos.y + 12}
                textAnchor="middle"
                fill="#F8FAFC"
                fontSize="12"
                fontWeight="600"
                fontFamily="JetBrains Mono"
              >
                {liveVal !== null ? liveVal.toFixed(2) : "—"}
              </text>
            </g>
          );
        })}

        {/* 64 Hidden Neurons (4 x 16) */}
        {hiddenPositions.map((pos, idx) => {
          const selected = focusNode?.layer === "hidden" && focusNode.index === idx;
          const liveH = hiddenNeurons[idx];
          const val = liveH ? liveH.contribution_to_logit : IDLE_TYPO_HO[idx];
          const ringColor = val >= 0 ? "#34D399" : "#FB7185";
          return (
            <g
              key={`thid-${idx}`}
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
                filter={selected ? "url(#nodeGlowTypo)" : undefined}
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

        {/* Output Softmax Ring */}
        <g
          className="cursor-pointer"
          onMouseEnter={() => setHoveredNode({ layer: "output", index: 0 })}
          onMouseLeave={() => setHoveredNode(null)}
          onClick={() =>
            setPinnedNode((prev) =>
              prev?.layer === "output" && prev.index === 0
                ? null
                : { layer: "output", index: 0 }
            )
          }
        >
          <circle
            cx={outputPos.x}
            cy={outputPos.y}
            r="84"
            fill="none"
            stroke={statusStroke}
            strokeOpacity="0.3"
            strokeWidth="1.5"
            className="animate-pulse-ring"
          />
          <circle
            cx={outputPos.x}
            cy={outputPos.y}
            r="70"
            fill="#070E1F"
            stroke={focusNode?.layer === "output" && focusNode.index === 0 ? "#22D3EE" : "#1E3A5F"}
            strokeWidth="4"
            filter="url(#nodeGlowTypo)"
          />
          {outNeuron && (
            <circle
              cx={outputPos.x}
              cy={outputPos.y}
              r="70"
              fill="none"
              stroke={statusStroke}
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
            fill="#67E8F9"
            fontSize="12.5"
            fontWeight="600"
            fontFamily="JetBrains Mono"
          >
            {outNeuron ? `→ ${outNeuron.target_word}` : "SOFTMAX · K=126"}
          </text>
        </g>

        {/* Top-5 Softmax Competitors list below ring */}
        <text
          x={outputPos.x}
          y="338"
          textAnchor="middle"
          fill="#94A3B8"
          fontSize="12"
          fontFamily="JetBrains Mono"
        >
          TOP SOFTMAX OUTPUTS (K=126)
        </text>
        {(topPreds.length > 0
          ? topPreds.slice(0, 5)
          : [
              { index: 0, word: "backpack", confidence_pct: 0, logit: 0, bias: 0, probability: 0 },
              { index: 1, word: "library", confidence_pct: 0, logit: 0, bias: 0, probability: 0 },
              { index: 2, word: "bottle", confidence_pct: 0, logit: 0, bias: 0, probability: 0 },
              { index: 3, word: "earbuds", confidence_pct: 0, logit: 0, bias: 0, probability: 0 },
              { index: 4, word: "umbrella", confidence_pct: 0, logit: 0, bias: 0, probability: 0 },
            ]
        ).map((cand, cIdx) => {
          const cy = 354 + cIdx * 52;
          const selected = focusNode?.layer === "output" && focusNode.index === cIdx;
          const barW = outNeuron ? Math.max(4, (cand.probability || 0) * 206) : 0;
          return (
            <g
              key={`tcand-${cIdx}`}
              className="cursor-pointer"
              onMouseEnter={() => setHoveredNode({ layer: "output", index: cIdx })}
              onMouseLeave={() => setHoveredNode(null)}
              onClick={() =>
                setPinnedNode((prev) =>
                  prev?.layer === "output" && prev.index === cIdx
                    ? null
                    : { layer: "output", index: cIdx }
                )
              }
            >
              <rect
                x={outputPos.x - 115}
                y={cy}
                width="230"
                height="42"
                rx="10"
                fill="#070E1F"
                stroke={selected ? "#22D3EE" : "#1E3A5F"}
                strokeWidth={selected ? 2 : 1.2}
              />
              {barW > 0 && (
                <rect
                  x={outputPos.x - 103}
                  y={cy + 31}
                  width={barW}
                  height="4"
                  rx="2"
                  fill={cIdx === 0 ? statusStroke : "#38BDF8"}
                  opacity="0.85"
                />
              )}
              <text
                x={outputPos.x - 102}
                y={cy + 21}
                fill="#E2E8F0"
                fontSize="12.5"
                fontWeight="600"
                fontFamily="JetBrains Mono"
              >
                #{cIdx + 1} {cand.word}
              </text>
              <text
                x={outputPos.x + 102}
                y={cy + 21}
                textAnchor="end"
                fill={cIdx === 0 ? "#6EE7B7" : "#94A3B8"}
                fontSize="12"
                fontWeight="600"
                fontFamily="JetBrains Mono"
              >
                {outNeuron ? `${cand.confidence_pct.toFixed(2)}%` : "—"}
              </text>
            </g>
          );
        })}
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
  );
}
