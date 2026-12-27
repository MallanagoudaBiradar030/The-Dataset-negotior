import { useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import type { Dataset, Recommendation, SearchResponse, Source } from "./types";

const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";
const SOURCES: Source[] = ["Hugging Face", "Kaggle", "OpenML", "UCI"];
const SCORE_WEIGHTS: Record<string, number> = {
  task_relevance: 25,
  semantic_similarity: 20,
  feature_compatibility: 20,
  metadata_quality: 15,
  domain_relevance: 10,
  usability: 10,
};
type ProviderConfiguration = Record<string, { configured: boolean; status: string }>;

function App() {
  const [description, setDescription] = useState("");
  const [selectedSources, setSelectedSources] = useState<Source[]>(SOURCES);
  const [results, setResults] = useState<Recommendation[]>([]);
  const [providers, setProviders] = useState<Record<string, string>>({});
  const [checked, setChecked] = useState<string[]>([]);
  const [filters, setFilters] = useState<Record<string, string[]>>({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [comparisonReady, setComparisonReady] = useState(false);
  const [compareLoading, setCompareLoading] = useState(false);
  const [sortBy, setSortBy] = useState<"score" | "name">("score");
  const [downloadProgress, setDownloadProgress] = useState<Record<string, number | null>>({});
  const [providerConfiguration, setProviderConfiguration] = useState<ProviderConfiguration>({});
  const [searchHistory, setSearchHistory] = useState<{ description: string; created_at: string }[]>([]);
  const [statusError, setStatusError] = useState("");

  useEffect(() => {
    let active = true;
    Promise.all([
      fetch(`${API}/api/providers/status`).then((response) => response.ok ? response.json() : null),
      fetch(`${API}/api/search/history`).then((response) => response.ok ? response.json() : null),
    ]).then(([status, history]) => {
      if (!active) return;
      if (status?.providers) setProviderConfiguration(status.providers);
      if (history?.items) setSearchHistory(history.items);
    }).catch(() => {
      if (active) setStatusError("Could not load provider setup or search history from the API.");
    });
    return () => { active = false; };
  }, []);

  async function search(event: FormEvent) {
    event.preventDefault();
    if (description.trim().length < 3) {
      setError("Describe your machine learning task in a little more detail.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const response = await fetch(`${API}/api/datasets/recommend`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ description, sources: selectedSources, limit_per_source: 10 }),
      });
      if (!response.ok) throw new Error((await response.json()).detail ?? "Dataset search failed.");
      const data: SearchResponse = await response.json();
      setResults(data.results);
      setProviders(data.providers);
      setComparisonReady(false);
      setFilters({});
      setChecked([]);
    } catch (reason) {
      setResults([]);
      setError(reason instanceof Error ? reason.message : "Could not connect to the dataset service.");
    } finally {
      setLoading(false);
    }
  }

  const filtered = useMemo(
    () => results.filter(({ dataset }) => Object.entries(filters).every(([key, values]) => {
      if (!values.length) return true;
      const actual = key === "source" ? [dataset.source]
        : key === "task" ? dataset.task_types
        : key === "domain" ? [dataset.domain ?? ""]
        : key === "data_format" ? dataset.data_format.split(",").map((value) => value.trim())
        : key === "license" ? [dataset.license ?? ""]
        : [dataset.download_url || dataset.source === "Kaggle" ? "download" : "view"];
      return actual.some((value) => values.includes(value));
    })).sort((a, b) => sortBy === "score"
      ? b.score - a.score
      : a.dataset.name.localeCompare(b.dataset.name)),
    [results, filters, sortBy],
  );
  const selected: Recommendation[] = results
    .filter(({ dataset }) => checked.includes(dataset.id))
    .slice(0, 5);

  function toggleSource(source: Source) {
    setSelectedSources((current) =>
      current.includes(source) ? current.filter((value) => value !== source) : [...current, source],
    );
  }

  async function download(dataset: Dataset) {
    try {
      const response = await fetch(
        `${API}/api/datasets/${encodeURIComponent(dataset.id)}/download`,
        { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(dataset) },
      );
      if (!response.ok) {
        const detail = (await response.json()).detail;
        throw new Error(detail ?? "Download failed.");
      }
      setDownloadProgress((current) => ({ ...current, [dataset.id]: null }));
      const total = Number(response.headers.get("content-length")) || 0;
      const reader = response.body?.getReader();
      const chunks: Uint8Array[] = [];
      let loaded = 0;
      if (!reader) throw new Error("The browser could not read the download stream.");
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.length;
        setDownloadProgress((current) => ({
          ...current,
          [dataset.id]: total ? Math.min(99, Math.round((loaded / total) * 100)) : null,
        }));
      }
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob(chunks));
      const disposition = response.headers.get("content-disposition");
      const filename = disposition?.match(/filename="?([^";]+)"?/i)?.[1];
      link.download = filename || `${dataset.id.replace(":", "-")}.${dataset.data_format.split(",")[0].trim()}`;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      setDownloadProgress((current) => ({ ...current, [dataset.id]: 100 }));
      window.setTimeout(() => setDownloadProgress((current) => {
        const next = { ...current };
        delete next[dataset.id];
        return next;
      }), 1500);
    } catch (reason) {
      setDownloadProgress((current) => {
        const next = { ...current };
        delete next[dataset.id];
        return next;
      });
      setError(reason instanceof Error ? reason.message : "Download failed.");
    }
  }

  async function compareSelected() {
    if (!selected.length) return;
    setCompareLoading(true);
    setError("");
    try {
      const response = await fetch(`${API}/api/datasets/compare`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset_ids: selected.map(({ dataset }) => dataset.id) }),
      });
      if (!response.ok) throw new Error((await response.json()).detail ?? "Comparison failed.");
      setComparisonReady(true);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not compare the selected datasets.");
    } finally {
      setCompareLoading(false);
    }
  }

  return (
    <main className="shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="AI Dataset Negotiator home">
          <span className="brand-mark">D</span> AI Dataset Negotiator
        </a>
        <a className="github-link" href="https://github.com/MallanagoudaBiradar030/The-Dataset-negotior" target="_blank" rel="noreferrer">Project repository ↗</a>
      </header>

      <section className="hero">
        <div className="eyebrow"><span className="pulse" /> INTELLIGENT DATASET DISCOVERY</div>
        <h1>AI Dataset Negotiator<br /><span>Find the right data for what you’re building.</span></h1>
        <p>Describe your ML task. Compare real datasets from trusted repositories.</p>
        <form className="search-panel" onSubmit={search}>
          <label htmlFor="task">What are you trying to solve?</label>
          <textarea
            id="task"
            value={description}
            onChange={(event) => setDescription(event.target.value)}
            placeholder="e.g. I need a dataset for predicting house prices using regression"
            rows={3}
            maxLength={2000}
          />
          <div className="search-bottom">
            <div className="source-list" aria-label="Dataset sources">
              {SOURCES.map((source) => (
                <label key={source} className="source-option">
                  <input type="checkbox" checked={selectedSources.includes(source)} onChange={() => toggleSource(source)} />
                  {source}
                </label>
              ))}
            </div>
            <button type="submit" className="primary-button" disabled={loading || selectedSources.length === 0}>
              {loading ? "Searching…" : "Find datasets"} <span aria-hidden="true">→</span>
            </button>
          </div>
        </form>
        {error && <p className="error" role="alert">{error}</p>}
      </section>

      {(Object.keys(providers).length > 0) && (
        <section className="provider-status" aria-label="Provider status">
          {Object.entries(providers).map(([source, status]) => (
            <span key={source} className={status.includes("successfully") ? "status-ok" : "status-warn"}>
              <i /> {source}: {status}
            </span>
          ))}
        </section>
      )}
      <details className="support-panels">
        <summary>Provider setup &amp; search history</summary>
        <div className="support-grid">
          <section aria-label="Provider configuration">
            <h2>Provider configuration</h2>
            {Object.entries(providerConfiguration).map(([source, config]) => (
              <p key={source}><strong>{source}</strong> · {config.configured ? config.status : "credentials required"}</p>
            ))}
            {!Object.keys(providerConfiguration).length && <p>{statusError || "Provider configuration is loading."}</p>}
          </section>
          <section aria-label="Recent searches">
            <h2>Recent searches</h2>
            {searchHistory.map((entry, index) => (
              <button className="history-item" key={`${entry.created_at}-${index}`} onClick={() => setDescription(entry.description)}>
                {entry.description}
              </button>
            ))}
            {!searchHistory.length && <p>Search history will appear here after your first search.</p>}
          </section>
        </div>
      </details>

      {results.length > 0 && (
        <>
          <section className="results-heading">
            <div><div className="eyebrow">YOUR MATCHES</div><h2>Recommended datasets <span className="count">{filtered.length}</span></h2></div>
            <div className="filter-controls">
              <FilterSelect label="Source" filterKey="source" values={results.map(({ dataset }) => dataset.source)} filters={filters} setFilters={setFilters} />
              <FilterSelect label="Task" filterKey="task" values={results.flatMap(({ dataset }) => dataset.task_types)} filters={filters} setFilters={setFilters} />
              <FilterSelect label="Domain" filterKey="domain" values={results.map(({ dataset }) => dataset.domain).filter((value): value is string => Boolean(value))} filters={filters} setFilters={setFilters} />
              <FilterSelect label="Format" filterKey="data_format" values={results.flatMap(({ dataset }) => dataset.data_format.split(",").map((value) => value.trim()))} filters={filters} setFilters={setFilters} />
              <FilterSelect label="License" filterKey="license" values={results.map(({ dataset }) => dataset.license).filter((value): value is string => Boolean(value))} filters={filters} setFilters={setFilters} />
              <FilterSelect label="Availability" filterKey="availability" values={results.map(({ dataset }) => dataset.download_url || dataset.source === "Kaggle" ? "download" : "view")} filters={filters} setFilters={setFilters} />
              <label className="filter-control">Sort by
                <select value={sortBy} onChange={(event) => setSortBy(event.target.value as "score" | "name")}>
                  <option value="score">Recommendation score</option>
                  <option value="name">Dataset name</option>
                </select>
              </label>
            </div>
          </section>
          <div className="results-grid">
            {filtered.map((item) => (
              <DatasetCard
                key={item.dataset.id}
                item={item}
                checked={checked.includes(item.dataset.id)}
                compareDisabled={!checked.includes(item.dataset.id) && checked.length >= 5}
                onCompare={(id) => {
                  setComparisonReady(false);
                  setChecked((current) => current.includes(id) ? current.filter((value) => value !== id) : current.length < 5 ? [...current, id] : current);
                }}
                onDownload={download}
                downloadProgress={downloadProgress[item.dataset.id]}
              />
            ))}
          </div>
          {selected.length > 0 && (
            <section className="comparison-controls">
              <p>{selected.length} verified dataset{selected.length === 1 ? "" : "s"} selected for comparison (maximum five).</p>
              <button className="secondary-button" onClick={compareSelected} disabled={compareLoading}>
                {compareLoading ? "Validating comparison…" : "Compare selected"}
              </button>
            </section>
          )}
          {comparisonReady && <Comparison recommendations={selected} />}
          {filtered.length === 0 && <p className="empty-state">No datasets match this source filter.</p>}
        </>
      )}

      {!loading && Object.keys(providers).length > 0 && results.length === 0 && (
        <p className="empty-state">
          {Object.values(providers).some((status) => status.includes("tested successfully"))
            ? "Only datasets with complete verified metadata are included. Try a broader search or another repository."
            : "No selected repository completed a search. Check provider status and credentials, then try again."}
        </p>
      )}
      <details className="methodology">
        <summary>Scoring methodology &amp; about</summary>
        <p>AI Dataset Negotiator helps ML practitioners discover, vet, and compare real datasets using verified metadata from independent repositories.</p>
        <p>Each verified dataset receives six independent 0–100 factor scores. Weighted contributions are task relevance (25%), semantic similarity (20%), feature compatibility (20%), metadata quality (15%), domain relevance (10%), and usability (10%). Contributions sum to the displayed score.</p>
        <p>Only repository metadata is assessed; dataset contents are not downloaded or inspected during recommendations.</p>
      </details>
      <footer>Scores are based on available repository metadata. Dataset contents are not downloaded or inspected during recommendations.</footer>
    </main>
  );
}

function DatasetCard({ item, checked, compareDisabled, onCompare, onDownload, downloadProgress }: {
  item: Recommendation; checked: boolean; compareDisabled: boolean;
  onCompare: (id: string) => void; onDownload: (dataset: Dataset) => void;
  downloadProgress?: number | null;
}) {
  const { dataset } = item;
  return (
    <article className="dataset-card">
      <div className="card-top">
        <span className={`source-badge ${dataset.source.toLowerCase().replace(" ", "-")}`}>{dataset.source}</span>
        <div className="score"><strong>{item.score.toFixed(4)}</strong><span>/ 100</span></div>
      </div>
      <h3>{dataset.name}</h3>
      <p className="description">{dataset.description}</p>
      <div className="tag-row">
        {(dataset.task_types.length ? dataset.task_types : [item.compatibility.status + " match"]).slice(0, 3).map((tag) => <span className="tag" key={tag}>{tag}</span>)}
        {dataset.data_type && <span className="tag muted">{dataset.data_type}</span>}
      </div>
      <div className="quality">
        <div className="quality-head"><span>Metadata quality</span><strong>{item.quality.score}%</strong></div>
        <div className="progress"><span style={{ width: `${item.quality.score}%` }} /></div>
        <span className="compatibility">{item.compatibility.status} compatibility · {item.quality.assessment}</span>
        <div className="indicators">{Object.entries(item.quality.indicators).filter(([, present]) => present).map(([name]) => name.replace(/_/g, " ")).join(" · ")}</div>
      </div>
      <p className="explanation">{item.explanation}</p>
      <details className="score-details">
        <summary>How the score was calculated</summary>
        {Object.entries(item.factors).map(([factor, value]) => {
          const label = factor.replace(/_/g, " ");
          const weight = SCORE_WEIGHTS[factor] ?? 0;
          const contribution = item.weighted_contributions[factor] ?? 0;
          return <span key={factor}>{label} ({weight}%) <b>{value.toFixed(2)}/100 · +{contribution.toFixed(4)}</b></span>;
        })}
      </details>
      <div className="metadata">
        <span>License <b>{dataset.license}</b></span>
        <span>Rows <b>{dataset.rows.toLocaleString()}</b></span>
        <span>Features <b>{dataset.feature_count.toLocaleString()}</b></span>
        <span>Format <b>{dataset.data_format}</b></span>
      </div>
      <details className="feature-details">
        <summary>Verified schema and target</summary>
        <p>Features: {dataset.features.join(", ")}</p>
        <p>Target: {dataset.target ?? "Verified unsupervised dataset"}</p>
      </details>
      <div className="card-actions">
        <a className="secondary-button" href={dataset.url} target="_blank" rel="noreferrer">View dataset ↗</a>
        {dataset.download_url || dataset.source === "Kaggle"
          ? <button className="secondary-button" onClick={() => onDownload(dataset)} disabled={downloadProgress !== undefined && downloadProgress !== 100}>
            {downloadProgress === null ? "Downloading…" : downloadProgress === undefined || downloadProgress === 100 ? "Download" : `Download ${downloadProgress}%`}
          </button>
          : <span className="unavailable">Use the official dataset page for access</span>}
        <label className="compare-check">
          <input type="checkbox" checked={checked} onChange={() => onCompare(dataset.id)} disabled={compareDisabled} />
          Compare
        </label>
      </div>
    </article>
  );
}

function FilterSelect({ label, filterKey, values, filters, setFilters }: {
  label: string;
  filterKey: string;
  values: string[];
  filters: Record<string, string[]>;
  setFilters: (value: Record<string, string[]>) => void;
}) {
  const options = [...new Set(values)].sort();
  if (!options.length) return null;
  return (
    <label className="filter-control">{label}
      <select value={filters[filterKey]?.[0] ?? ""} onChange={(event) => setFilters({ ...filters, [filterKey]: event.target.value ? [event.target.value] : [] })}>
        <option value="">All</option>
        {options.map((option) => <option value={option} key={option}>{option}</option>)}
      </select>
    </label>
  );
}

function Comparison({ recommendations }: { recommendations: Recommendation[] }) {
  const datasets = recommendations.map(({ dataset }) => dataset);
  const columns: [string, (dataset: Dataset) => string, (dataset: Dataset) => boolean][] = [
    ["Repository", (dataset) => dataset.source, () => true],
    ["Description", (dataset) => dataset.description ?? "", (dataset) => Boolean(dataset.description)],
    ["License", (dataset) => dataset.license ?? "", (dataset) => Boolean(dataset.license)],
    ["Dataset size", (dataset) => `${(dataset.size_bytes! / 1_000_000).toFixed(1)} MB`, (dataset) => Boolean(dataset.size_bytes)],
    ["Rows", (dataset) => dataset.rows.toLocaleString(), () => true],
    ["Feature count", (dataset) => dataset.feature_count.toLocaleString(), () => true],
    ["Feature names", (dataset) => dataset.features.join(", "), () => true],
    ["Target", (dataset) => dataset.target ?? "Verified unsupervised dataset", () => true],
    ["ML task", (dataset) => dataset.task_types.join(", "), () => true],
    ["Format", (dataset) => dataset.data_format, () => true],
    ["Direct download", (dataset) => dataset.download_url ? "Available" : "Official page", () => true],
  ];
  return (
    <section className="comparison">
      <div className="eyebrow">SIDE BY SIDE</div><h2>Compare datasets <span className="count">{datasets.length}/5</span></h2>
      <div className="table-scroll"><table><thead><tr><th>Dataset</th>{datasets.map((dataset) => <th key={dataset.id}><a href={dataset.url} target="_blank" rel="noreferrer">{dataset.name}</a></th>)}</tr></thead>
        <tbody><tr><th>Recommendation</th>{recommendations.map((item) => <td key={item.dataset.id}>{item.score.toFixed(4)}/100</td>)}</tr>
          {Object.keys(SCORE_WEIGHTS).map((factor) => <tr key={factor}><th>{factor.replace(/_/g, " ")} ({SCORE_WEIGHTS[factor]}%)</th>{recommendations.map((item) => <td key={item.dataset.id}>{item.factors[factor as keyof typeof item.factors].toFixed(2)}/100 · +{item.weighted_contributions[factor].toFixed(4)}</td>)}</tr>)}
          {columns.filter(([, , include]) => datasets.every(include)).map(([label, value]) => <tr key={label}><th>{label}</th>{datasets.map((dataset) => <td key={dataset.id}>{value(dataset)}</td>)}</tr>)}</tbody>
      </table></div>
    </section>
  );
}

export default App;
