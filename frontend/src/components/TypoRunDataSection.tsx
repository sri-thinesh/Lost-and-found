import { ArrowLeft, ArrowRight, CheckCircle2, XCircle } from "lucide-react";
import type { TypoEvaluationRecord } from "../types/lostFound";

interface TypoRunDataSectionProps {
  traces: TypoEvaluationRecord[];
  activeTrace: TypoEvaluationRecord | null;
  onSelectTrace: (traceId: string) => void;
  onCollapseTypo: () => void;
}

export function TypoRunDataSection({
  traces,
  activeTrace,
  onSelectTrace,
  onCollapseTypo,
}: TypoRunDataSectionProps) {
  return (
    <section
      id="run-data"
      className="mx-auto max-w-6xl px-4 sm:px-6 py-12 sm:py-16 space-y-8 border-t border-slate-800/80"
    >
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <p className="text-xs sm:text-sm font-mono uppercase tracking-widest text-cyan-400 mb-1">
            Stage 0 · Typo Net Output
          </p>
          <h2 className="text-2xl sm:text-3xl font-display font-semibold text-slate-100">
            Typo Net Output & Contribution
          </h2>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-sm font-mono text-slate-300">
          <span>Words Checked: {traces.length}</span>
          <button
            type="button"
            onClick={onCollapseTypo}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#080E1E] hover:border-cyan-400/50 hover:text-cyan-300 px-3 py-1 text-xs sm:text-sm font-mono text-slate-200 transition cursor-pointer"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Full Network (5→20→1)
          </button>
        </div>
      </div>

      {traces.length === 0 ? (
        <div className="rounded-2xl border border-slate-800 bg-[#080E1E] p-6 sm:p-8 text-center space-y-2">
          <p className="text-base font-medium text-slate-200">
            No Lost & Found pairs reported yet.
          </p>
          <p className="text-sm text-slate-300">
            Submit at least one Lost sentence and one Found sentence on{" "}
            <code className="text-cyan-300">/</code> to see Typo Net output readings here.
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {traces.map((item) => {
            const isSelected = activeTrace?.id === item.id;
            const out = item.neural_trace.output_neuron;

            return (
              <div
                key={item.id}
                onClick={() => onSelectTrace(item.id)}
                className={`rounded-2xl border p-4 sm:p-6 transition cursor-pointer ${
                  isSelected
                    ? "border-cyan-400/60 bg-[#091329]"
                    : "border-slate-800 bg-[#070C1A] hover:border-slate-700"
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                  <div className="flex flex-wrap items-center gap-3">
                    {item.gate_status === "corrected" ? (
                      <span className="inline-flex items-center gap-1.5 text-xs sm:text-sm font-mono uppercase tracking-wider px-3 py-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 text-emerald-300">
                        <CheckCircle2 className="h-4 w-4" />
                        Typo Fixed ({item.side})
                      </span>
                    ) : item.gate_status === "verified_clean" ? (
                      <span className="inline-flex items-center gap-1.5 text-xs sm:text-sm font-mono uppercase tracking-wider px-3 py-1 rounded-full border border-cyan-500/40 bg-cyan-500/15 text-cyan-300">
                        <CheckCircle2 className="h-4 w-4" />
                        Verified Clean ({item.side})
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1.5 text-xs sm:text-sm font-mono uppercase tracking-wider px-3 py-1 rounded-full border border-rose-500/35 bg-rose-500/10 text-rose-300">
                        <XCircle className="h-4 w-4" />
                        Kept Original ({item.side})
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

                <div className="rounded-xl border border-slate-800/90 bg-[#040812] p-4 space-y-2">
                  <div className="flex flex-wrap items-center gap-2 text-base font-mono">
                    <span className="text-slate-100 font-semibold">{item.token}</span>
                    <ArrowRight className="h-4 w-4 text-slate-400" />
                    <span className="text-emerald-300 font-semibold">
                      {item.applied_word}
                    </span>
                    <span className="text-xs text-slate-400">
                      (top neuron: {out.target_word} · {out.likelihood_pct.toFixed(2)}%)
                    </span>
                  </div>
                  <p className="text-xs sm:text-sm font-mono text-slate-300 leading-relaxed">
                    {item.gate_status === "corrected"
                      ? `Contribution: Fixed "${item.token}" → "${item.applied_word}" before Category & Description scoring (${item.gate_reason}).`
                      : item.gate_status === "verified_clean"
                      ? `Contribution: Confirmed "${item.token}" is clean (${out.likelihood_pct.toFixed(1)}%) and passed straight into feature extraction.`
                      : `Contribution: No overwrite (${item.gate_reason}); kept "${item.token}" untouched.`}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
