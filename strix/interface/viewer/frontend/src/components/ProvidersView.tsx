import { useCallback, useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, KeyRound, Loader2 } from "lucide-react";
import {
  fetchProviders,
  saveProviders,
  testProviders,
  type ProviderConfig,
  type ProviderInput,
  type ProviderPreset,
} from "@/data/serverSource";

const ERRORS: Record<string, string> = {
  model_required: "Enter a model, e.g. openai/gpt-6.1-sol or acp/claude.",
  invalid_api_base: "The API base must start with http:// or https://.",
  invalid_api_type: "Unknown API type.",
  invalid_reasoning_effort: "Unknown reasoning effort.",
  invalid_value: "A field has an invalid value (too long, or contains a line break).",
  forbidden: "This browser is not authorized. Reopen the link printed by `strix view`.",
  missing_header: "Request was rejected. Reload the page and try again.",
};

const inputCls =
  "w-full rounded-lg border border-[#2a2a2a] bg-black px-3 py-2 text-sm text-white placeholder:text-[#555] focus:border-[#555] focus:outline-none";
const labelCls = "block text-xs font-medium uppercase tracking-wide text-[#888] mb-1.5";

type Notice = { kind: "ok" | "error"; text: string } | null;

export default function ProvidersView() {
  const [config, setConfig] = useState<ProviderConfig | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [form, setForm] = useState<ProviderInput>({
    model: "",
    api_base: "",
    api_type: "",
    reasoning_effort: "high",
  });
  const [newKey, setNewKey] = useState("");
  const [clearKey, setClearKey] = useState(false);
  const [busy, setBusy] = useState<"save" | "test" | null>(null);
  const [notice, setNotice] = useState<Notice>(null);

  const apply = useCallback((cfg: ProviderConfig) => {
    setConfig(cfg);
    setForm({
      model: cfg.model,
      api_base: cfg.api_base,
      api_type: cfg.api_type,
      reasoning_effort: cfg.reasoning_effort,
    });
    setNewKey("");
    setClearKey(false);
  }, []);

  useEffect(() => {
    fetchProviders()
      .then(apply)
      .catch(() =>
        setLoadError("Could not load provider settings. Reopen the link printed by `strix view`.")
      );
  }, [apply]);

  const payload = (): ProviderInput => ({
    ...form,
    api_key: clearKey ? "" : newKey.trim() ? newKey.trim() : undefined,
  });

  const choosePreset = (preset: ProviderPreset) => {
    setForm((f) => ({ ...f, model: preset.model, api_base: preset.api_base }));
    setNotice(null);
  };

  const onSave = async () => {
    setBusy("save");
    setNotice(null);
    const res = await saveProviders(payload());
    setBusy(null);
    if (res.ok) {
      apply(res.config);
      setNotice({ kind: "ok", text: "Saved. New scans will use this provider." });
    } else {
      setNotice({ kind: "error", text: ERRORS[res.error] ?? res.error });
    }
  };

  const onTest = async () => {
    setBusy("test");
    setNotice(null);
    const res = await testProviders(payload());
    setBusy(null);
    setNotice(
      res.ok
        ? { kind: "ok", text: res.detail || "Connection works." }
        : { kind: "error", text: ERRORS[res.error] ?? res.error }
    );
  };

  if (loadError) {
    return <div className="rounded-lg border border-red-500/30 bg-red-500/5 px-4 py-3 text-sm text-red-300">{loadError}</div>;
  }
  if (!config) return <p className="text-sm text-[#888]">Loading…</p>;

  const isAcp = form.model.startsWith("acp/");
  const overridden = (name: string) => config.env_overrides.includes(name);

  return (
    <div className="max-w-2xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-white">Providers</h1>
        <p className="mt-1 text-sm text-[#888]">
          The LLM Strix scans with. Saved to <code className="font-mono text-[#aaa]">{config.config_path}</code>, the same file the CLI
          reads, so this is what <code className="font-mono text-[#aaa]">strix</code> runs with.
        </p>
      </div>

      {config.env_overrides.length > 0 && (
        <div className="flex gap-2 rounded-lg border border-yellow-500/30 bg-yellow-500/5 px-4 py-3 text-sm text-yellow-200">
          <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0" aria-hidden="true" />
          <span>
            An environment variable overrides: <b>{config.env_overrides.join(", ")}</b>. What you save here is used only when that
            variable is unset in the shell that starts Strix.
          </span>
        </div>
      )}

      <div>
        <span className={labelCls}>Start from a preset</span>
        <div className="flex flex-wrap gap-2">
          {config.presets.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => choosePreset(p)}
              className="cursor-pointer rounded-lg border border-[#2a2a2a] px-3 py-1.5 text-xs text-[#ccc] transition-colors hover:border-[#555] hover:text-white"
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      <div className="space-y-4 rounded-xl border border-[#222] bg-[rgba(255,255,255,0.02)] p-5">
        <div>
          <label className={labelCls} htmlFor="prov-model">Model</label>
          <input
            id="prov-model"
            className={inputCls}
            value={form.model}
            placeholder="provider/model, e.g. openrouter/z-ai/glm-5.3"
            onChange={(e) => setForm({ ...form, model: e.target.value })}
            spellCheck={false}
          />
          {isAcp && (
            <p className="mt-1.5 text-xs text-[#888]">
              ACP agents use their own login (for example your <code className="font-mono">claude</code> or{" "}
              <code className="font-mono">opencode</code> sign-in). No API key needed. See the ACP docs for{" "}
              <code className="font-mono">STRIX_ACP_ALLOW_HOST_TOOLS</code> before using opencode or pi.
            </p>
          )}
        </div>

        {!isAcp && (
          <>
            <div>
              <label className={labelCls} htmlFor="prov-base">API base URL (optional)</label>
              <input
                id="prov-base"
                className={inputCls}
                value={form.api_base}
                placeholder="https://your-gateway.example/v1"
                onChange={(e) => setForm({ ...form, api_base: e.target.value })}
                spellCheck={false}
              />
              {overridden("api_base") && <p className="mt-1 text-xs text-yellow-300">Overridden by an environment variable.</p>}
            </div>

            <div>
              <label className={labelCls} htmlFor="prov-key">
                <KeyRound className="mr-1 inline h-3 w-3" aria-hidden="true" />
                API key
              </label>
              <input
                id="prov-key"
                type="password"
                autoComplete="off"
                className={inputCls}
                value={newKey}
                disabled={clearKey}
                placeholder={config.api_key_set ? "A key is stored. Leave blank to keep it." : "Paste your API key"}
                onChange={(e) => setNewKey(e.target.value)}
              />
              <div className="mt-1.5 flex items-center justify-between text-xs text-[#666]">
                <span>Stored with owner-only permissions and never shown again.</span>
                {config.api_key_set && (
                  <label className="flex cursor-pointer items-center gap-1.5 text-[#999]">
                    <input type="checkbox" checked={clearKey} onChange={(e) => setClearKey(e.target.checked)} />
                    Remove stored key
                  </label>
                )}
              </div>
              {overridden("api_key") && <p className="mt-1 text-xs text-yellow-300">Overridden by an environment variable.</p>}
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className={labelCls} htmlFor="prov-type">API type</label>
                <select
                  id="prov-type"
                  className={inputCls}
                  value={form.api_type}
                  onChange={(e) => setForm({ ...form, api_type: e.target.value })}
                >
                  <option value="">Auto</option>
                  {config.api_types.map((t) => (
                    <option key={t} value={t}>{t}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className={labelCls} htmlFor="prov-effort">Reasoning effort</label>
                <select
                  id="prov-effort"
                  className={inputCls}
                  value={form.reasoning_effort}
                  onChange={(e) => setForm({ ...form, reasoning_effort: e.target.value })}
                >
                  {config.reasoning_efforts.map((t) => (
                    <option key={t} value={t}>{t}</option>
                  ))}
                </select>
              </div>
            </div>
          </>
        )}
      </div>

      {notice && (
        <div
          role="status"
          className={`flex gap-2 rounded-lg border px-4 py-3 text-sm ${
            notice.kind === "ok"
              ? "border-emerald-500/30 bg-emerald-500/5 text-emerald-300"
              : "border-red-500/30 bg-red-500/5 text-red-300"
          }`}
        >
          {notice.kind === "ok" ? (
            <CheckCircle2 className="mt-0.5 h-4 w-4 flex-shrink-0" aria-hidden="true" />
          ) : (
            <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0" aria-hidden="true" />
          )}
          <span className="break-words">{notice.text}</span>
        </div>
      )}

      <div className="flex gap-3">
        <button
          type="button"
          onClick={() => void onSave()}
          disabled={busy !== null || !form.model.trim()}
          className="cursor-pointer rounded-lg bg-white px-4 py-2 text-sm font-semibold text-black transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {busy === "save" ? "Saving…" : "Save"}
        </button>
        <button
          type="button"
          onClick={() => void onTest()}
          disabled={busy !== null || !form.model.trim()}
          className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-[#2a2a2a] px-4 py-2 text-sm text-[#ddd] transition-colors hover:border-[#555] disabled:cursor-not-allowed disabled:opacity-40"
        >
          {busy === "test" && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
          Test connection
        </button>
      </div>
    </div>
  );
}
