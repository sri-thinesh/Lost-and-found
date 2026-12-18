import { useState, type FormEvent } from "react";
import type { ReportEntry, ReportKind } from "../types/lostFound";

interface DraftReport {
  id: number;
  kind: ReportKind;
  sentence: string;
}

interface LostFoundWorkspaceProps {
  reports: ReportEntry[];
  onSubmitReports: (items: { kind: ReportKind; sentence: string }[]) => Promise<void>;
  onOpenVisualizer: () => void;
}

export function LostFoundWorkspace({
  reports,
  onSubmitReports,
  onOpenVisualizer,
}: LostFoundWorkspaceProps) {
  const [activeKind, setActiveKind] = useState<ReportKind>("lost");
  const [drafts, setDrafts] = useState<DraftReport[]>([
    { id: 1, kind: "lost", sentence: "" },
  ]);
  const [submitting, setSubmitting] = useState(false);

  function handleSelectKind(nextKind: ReportKind) {
    setActiveKind(nextKind);
    setDrafts((prev) =>
      prev.map((d, idx) =>
        idx === 0 && !d.sentence.trim() ? { ...d, kind: nextKind } : d
      )
    );
  }

  function handleAddDraft() {
    setDrafts((prev) => [
      ...prev,
      { id: Date.now() + prev.length, kind: activeKind, sentence: "" },
    ]);
  }

  function handleUpdateDraft(id: number, patch: Partial<DraftReport>) {
    setDrafts((prev) =>
      prev.map((d) => (d.id === id ? { ...d, ...patch } : d))
    );
  }

  function handleRemoveDraft(id: number) {
    setDrafts((prev) => (prev.length > 1 ? prev.filter((d) => d.id !== id) : prev));
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const valid = drafts
      .map((d) => ({ kind: d.kind, sentence: d.sentence.trim() }))
      .filter((d) => d.sentence.length > 0);
    if (valid.length === 0) return;

    setSubmitting(true);
    try {
      await onSubmitReports(valid);
      setDrafts([{ id: Date.now(), kind: activeKind, sentence: "" }]);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="min-h-screen bg-white text-black">
      <header className="border-b-2 border-[#6B4423] bg-white">
        <div className="mx-auto max-w-2xl px-4 sm:px-6 h-14 flex items-center justify-between gap-3">
          <span className="text-base sm:text-lg font-bold text-black">
            Search & Found
          </span>
          <a
            href="/visualizer"
            onClick={(e) => {
              e.preventDefault();
              onOpenVisualizer();
            }}
            className="border-2 border-[#6B4423] bg-white hover:bg-[#F5EBE0] px-3.5 py-1.5 text-xs sm:text-sm font-semibold text-black cursor-pointer"
          >
            AI Visualizer
          </a>
        </div>
      </header>

      <main className="mx-auto max-w-2xl px-4 sm:px-6 py-6 sm:py-10 space-y-6 sm:space-y-8">
        <section className="border-2 border-[#6B4423] bg-white p-4 sm:p-6">
          <div className="grid grid-cols-2 gap-2.5 sm:gap-3 mb-5">
            <button
              type="button"
              onClick={() => handleSelectKind("lost")}
              className={`border-2 border-[#6B4423] py-2.5 text-sm font-semibold text-black cursor-pointer ${
                activeKind === "lost" ? "bg-[#E6D5C3]" : "bg-white hover:bg-[#F5EBE0]"
              }`}
            >
              Lost Sentence
            </button>
            <button
              type="button"
              onClick={() => handleSelectKind("found")}
              className={`border-2 border-[#6B4423] py-2.5 text-sm font-semibold text-black cursor-pointer ${
                activeKind === "found" ? "bg-[#E6D5C3]" : "bg-white hover:bg-[#F5EBE0]"
              }`}
            >
              Found Sentence
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            {drafts.map((draft, index) => (
              <div
                key={draft.id}
                className="border border-[#6B4423] bg-white p-3 sm:p-3.5 space-y-2.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => handleUpdateDraft(draft.id, { kind: "lost" })}
                      className={`border border-[#6B4423] px-3 py-1 text-xs font-medium text-black cursor-pointer ${
                        draft.kind === "lost" ? "bg-[#E6D5C3]" : "bg-white"
                      }`}
                    >
                      Lost
                    </button>
                    <button
                      type="button"
                      onClick={() => handleUpdateDraft(draft.id, { kind: "found" })}
                      className={`border border-[#6B4423] px-3 py-1 text-xs font-medium text-black cursor-pointer ${
                        draft.kind === "found" ? "bg-[#E6D5C3]" : "bg-white"
                      }`}
                    >
                      Found
                    </button>
                  </div>

                  {drafts.length > 1 && (
                    <button
                      type="button"
                      onClick={() => handleRemoveDraft(draft.id)}
                      className="text-xs border border-[#6B4423] px-2.5 py-1 bg-white hover:bg-[#F5EBE0] text-black cursor-pointer"
                    >
                      Remove ({index + 1})
                    </button>
                  )}
                </div>

                <textarea
                  rows={2}
                  required={index === 0}
                  value={draft.sentence}
                  onChange={(e) =>
                    handleUpdateDraft(draft.id, { sentence: e.target.value })
                  }
                  placeholder={
                    draft.kind === "lost"
                      ? "Write lost sentence..."
                      : "Write found sentence..."
                  }
                  className="w-full border border-[#6B4423] bg-white px-3 py-2 text-sm text-black focus:outline-none"
                />
              </div>
            ))}

            <div className="flex flex-col sm:flex-row gap-3">
              <button
                type="button"
                onClick={handleAddDraft}
                className="w-full sm:w-1/2 border-2 border-[#6B4423] bg-white hover:bg-[#F5EBE0] py-2.5 text-sm font-medium text-black cursor-pointer"
              >
                + Add Another Report
              </button>
              <button
                type="submit"
                disabled={submitting}
                className="w-full sm:w-1/2 border-2 border-[#6B4423] bg-[#E6D5C3] hover:bg-[#D8BFAA] py-2.5 text-sm font-bold text-black cursor-pointer disabled:opacity-60"
              >
                {submitting ? "Submitting..." : "Submit"}
              </button>
            </div>
          </form>
        </section>

        {reports.length > 0 && (
          <section className="border-2 border-[#6B4423] bg-white p-4 sm:p-5 space-y-3">
            <h2 className="text-sm font-bold text-black border-b border-[#6B4423] pb-2">
              Submitted Reports ({reports.length})
            </h2>
            <div className="space-y-2.5">
              {reports.map((item) => (
                <div
                  key={item.id}
                  className="border border-[#6B4423] bg-white px-3 sm:px-3.5 py-2.5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 text-sm"
                >
                  <div className="flex items-start gap-2.5 min-w-0">
                    <span className="border border-[#6B4423] bg-[#F5EBE0] px-2 py-0.5 text-xs font-semibold uppercase text-black shrink-0">
                      {item.kind}
                    </span>
                    <span className="text-black break-words">{item.sentence}</span>
                  </div>
                  <span className="text-xs text-black shrink-0">{item.createdAt}</span>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
