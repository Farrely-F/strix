import { useCallback, useEffect, useState } from "react";
import { AlertCircle, Loader2, Play, Square } from "lucide-react";
import { fetchScan, startScan, stopScan, type ScanStatus } from "@/data/serverSource";

const ERRORS: Record<string, string> = {
  invalid_target: "Enter a URL (https://…) or a path to a local folder.",
  target_not_found: "That path does not exist on this machine.",
  invalid_scan_mode: "Unknown scan mode.",
  invalid_instruction: "The instructions are too long (8000 characters max).",
  no_provider: "Set up a provider first (Providers tab).",
  scan_already_running: "A scan is already running.",
  launch_unavailable: "Starting scans is only available when the viewer is bound to localhost.",
  forbidden: "This browser is not authorized. Reopen the link printed by `strix ui`.",
  missing_header: "Request was rejected. Reload the page and try again.",
};

const inputCls =
  "w-full rounded-lg border border-[#2a2a2a] bg-black px-3 py-2 text-sm text-white placeholder:text-[#555] focus:border-[#555] focus:outline-none";
const labelCls = "block text-xs font-medium uppercase tracking-wide text-[#888] mb-1.5";

interface Props {
  onOpenRun: (name: string) => void;
}

export default function NewScanView({ onOpenRun }: Props) {
  const [status, setStatus] = useState<ScanStatus>({ state: "idle" });
  const [target, setTarget] = useState("");
  const [mode, setMode] = useState("deep");
  const [instruction, setInstruction] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const active = status.state === "running" || status.state === "stopping";

  const refresh = useCallback(async () => {
    try {
      setStatus(await fetchScan());
    } catch {
      setError(ERRORS.forbidden);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => void refresh(), 2000);
    return () => clearInterval(timer);
  }, [active, refresh]);

  const onStart = async () => {
    setBusy(true);
    setError(null);
    const res = await startScan({ target, scan_mode: mode, instruction });
    setBusy(false);
    if (res.ok) setStatus(res.status);
    else setError(ERRORS[res.error] ?? res.error);
  };

  const onStop = async () => {
    setBusy(true);
    const res = await stopScan();
    setBusy(false);
    if (res.ok) setStatus(res.status);
  };

  const failed = status.state === "failed";
  return (
    <div className="max-w-2xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-white">New scan</h1>
        <p className="mt-1 text-sm text-[#888]">
          Runs the same scan as <code className="font-mono text-[#aaa]">strix --target …</code> on this machine, with the provider saved
          on the Providers tab. Only scan systems you are authorized to test.
        </p>
      </div>

      {!active && (
        <div className="space-y-4 rounded-xl border border-[#222] bg-[rgba(255,255,255,0.02)] p-5">
          <div>
            <label className={labelCls} htmlFor="scan-target">Target</label>
            <input
              id="scan-target"
              className={inputCls}
              value={target}
              placeholder="https://staging.example.com  or  /path/to/app"
              onChange={(e) => setTarget(e.target.value)}
              spellCheck={false}
            />
          </div>
          <div>
            <label className={labelCls} htmlFor="scan-mode">Scan mode</label>
            <select id="scan-mode" className={inputCls} value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="quick">quick: fast checks</option>
              <option value="standard">standard: routine testing</option>
              <option value="deep">deep: thorough review</option>
            </select>
          </div>
          <div>
            <label className={labelCls} htmlFor="scan-instruction">Instructions (optional)</label>
            <textarea
              id="scan-instruction"
              className={`${inputCls} h-24 resize-y`}
              value={instruction}
              placeholder="Focus areas, credentials for a test account, things to skip…"
              onChange={(e) => setInstruction(e.target.value)}
            />
          </div>
          <button
            type="button"
            onClick={() => void onStart()}
            disabled={busy || !target.trim()}
            className="inline-flex cursor-pointer items-center gap-2 rounded-lg bg-white px-4 py-2 text-sm font-semibold text-black transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            Start scan
          </button>
        </div>
      )}

      {error && (
        <div role="alert" className="flex gap-2 rounded-lg border border-red-500/30 bg-red-500/5 px-4 py-3 text-sm text-red-300">
          <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {status.state !== "idle" && (
        <div className="space-y-3 rounded-xl border border-[#222] bg-[rgba(255,255,255,0.02)] p-5">
          <div className="flex items-center gap-3">
            {active && <Loader2 className="h-4 w-4 animate-spin text-[#aaa]" aria-hidden="true" />}
            <div className="min-w-0 flex-1">
              <div className="text-sm font-medium capitalize text-white">
                {status.state}
                {failed && status.exit_code != null ? ` (exit code ${status.exit_code})` : ""}
              </div>
              <div className="truncate text-xs text-[#888]">
                {status.target} · {status.scan_mode}
              </div>
            </div>
            {status.run && (
              <button
                type="button"
                onClick={() => onOpenRun(status.run as string)}
                className="cursor-pointer rounded-lg border border-[#2a2a2a] px-3 py-1.5 text-xs text-[#ddd] hover:border-[#555]"
              >
                Open run
              </button>
            )}
            {active && (
              <button
                type="button"
                onClick={() => void onStop()}
                disabled={busy || status.state === "stopping"}
                className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-red-500/40 px-3 py-1.5 text-xs text-red-300 hover:bg-red-500/10 disabled:opacity-40"
              >
                <Square className="h-3 w-3" aria-hidden="true" />
                {status.state === "stopping" ? "Stopping…" : "Stop"}
              </button>
            )}
          </div>
          {failed && (
            <p className="text-xs text-red-300">The scan ended with an error. The end of its output is below.</p>
          )}
          {status.log_tail && status.log_tail.length > 0 && (
            <pre className="max-h-72 overflow-auto rounded-lg bg-black p-3 text-[11px] leading-relaxed text-[#aaa]">
              {status.log_tail.join("\n")}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
