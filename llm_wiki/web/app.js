"use strict";

const $ = (selector) => document.querySelector(selector);
const state = { meta: null, request: 0, pageRequest: 0, querying: false, compiling: false };
const escapeText = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[char]);
const duration = (ms) => `${(ms / 1000).toFixed(ms < 1000 ? 2 : 1)} s`;

function pageLink(id, label) {
  return `<button type="button" class="page-link" data-page="${escapeText(id)}">${escapeText(label)}</button>`;
}

async function api(url) {
  const response = await fetch(url);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? "The request failed.");
  return data;
}

async function stream(url, payload, render) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw new Error((await response.json()).error ?? "The request failed.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let final = null;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      if (done && buffer.trim()) lines.push(buffer);
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.type === "error") throw new Error(event.error);
        render(event);
        final = event;
      }
      if (done) return final;
    }
  } finally {
    await reader.cancel();
  }
}

async function refreshMeta() {
  const firstLoad = !state.meta;
  state.meta = await api("/api/state");
  const { model, examples, pages, categories } = state.meta;
  $("#corpus").textContent = `Apollo program · ${pages} wiki pages`;
  $("#model-label").hidden = !model;
  $("#model-label").textContent = model ? `OpenAI · ${model}` : "";
  $("#setup").hidden = Boolean(model);
  $("#run").disabled = !model || state.querying;
  $("#import").disabled = !model || state.compiling;
  if (firstLoad) {
    for (const example of examples) $("#example").add(new Option(example.label, example.id));
  }
  const category = $("#category");
  const selected = category.value;
  category.replaceChildren(new Option("All categories", ""));
  for (const entry of categories) category.add(new Option(entry));
  category.value = categories.includes(selected) ? selected : "";
}

function switchView(name) {
  if (!["query", "wiki", "compile", "errors"].includes(name)) return;
  document.querySelectorAll(".view").forEach((view) => { view.hidden = view.id !== `view-${name}`; });
  document.querySelectorAll(".nav-item").forEach((tab) => {
    const active = tab.dataset.view === name;
    tab.classList.toggle("active", active);
    if (active) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  });
  if (name === "wiki") void renderDirectory();
  if (name === "errors") void renderErrors();
}

function traceRow(target, title, preview, { detail = "", time, tool = false, pass = false } = {}) {
  const row = document.createElement("li");
  row.className = "trace-row";
  const label = `<span class="trace-label${tool ? " mono" : ""}${pass ? " check-pass" : ""}">${escapeText(title)}</span>`;
  const content = `
    ${time === undefined ? "" : `<time class="trace-time">${duration(time)}</time>`}
    ${label}
    <span class="trace-preview">${escapeText(preview)}</span>`;
  row.innerHTML = detail ? `<details><summary>${content}</summary><div class="trace-body">${detail}</div></details>`
    : content;
  target.append(row);
}

function showTraceStatus(text, busy = false) {
  const element = $("#trace-status");
  element.textContent = text;
  element.hidden = !text;
  element.classList.toggle("busy", busy);
}

function queryEvent(event) {
  $("#run-metrics").hidden = false;
  $("#call-count").textContent = `${event.calls} / ${state.meta.budget} tool calls`;
  $("#model-count").textContent = `${event.rounds} model ${event.rounds === 1 ? "turn" : "turns"}`;
  $("#token-count").hidden = !event.tokens;
  $("#token-count").textContent = `${event.tokens.toLocaleString()} tokens`;
  const trace = $("#trace");
  if (event.type === "model") {
    showTraceStatus("Waiting for OpenAI…", true);
  } else if (event.type === "search") {
    const matches = event.results.map((page) => `
      <li>${pageLink(page.id, page.title)} <code>${escapeText(page.id)}</code>
      <span> · score ${escapeText(page.score)}</span>
      <small class="score-parts">${Object.entries(page.score_parts ?? {}).filter(([, value]) => value)
        .map(([key, value]) => `+${escapeText(value)} ${escapeText({
          title_alias: "title or alias", metadata: "category or summary", body: "page facts", phrase: "phrase match",
        }[key])}`).join(" · ")}</small></li>`).join("");
    traceRow(trace, "wiki_search", `“${event.query}” · ${event.results.length} matches`, {
      time: event.ms, tool: true, detail: matches ? `
        <p>Search scores rank pages by how closely their text matches the query. Titles and aliases carry the most weight.</p>
        <ul>${matches}</ul>` : "",
    });
  } else if (event.type === "read") {
    const names = [...event.directories, ...event.pages].map((page) => page.title);
    const preview = names.slice(0, 3).join(", ") + (names.length > 3 ? ` + ${names.length - 3} more` : "");
    const pages = event.pages.map((page) => `
      <li>${pageLink(page.id, page.title)} <code>${escapeText(page.id)}</code></li>`).join("");
    const directories = event.directories.map((directory) => `
      <li><code>${escapeText(directory.id)}</code> · ${escapeText(directory.count)} entries</li>`).join("");
    const paths = event.edges.map((edge) => `
      <code class="path">${escapeText(edge.from)} → ${escapeText(edge.to)}</code>`).join("");
    const links = event.edges.filter((edge) => edge.kind !== "directory").length;
    const label = links ? `${preview} · ${links} linked` : preview;
    traceRow(trace, "wiki_read", label || "No pages opened", {
      time: event.ms, tool: true, detail: `<ul>${pages}${directories}</ul>${paths}`,
    });
  } else if (event.type === "check") {
    const route = event.coverage?.complete
      ? `<p>${escapeText(event.coverage.verified_endpoints)} linked endpoints verified via ${escapeText(event.coverage.categories.join(" → "))}.</p>`
      : "";
    traceRow(trace, event.sufficient ? "Evidence sufficient" : "Evidence gap", event.detail, {
      time: event.ms, pass: event.sufficient, detail: route,
    });
  } else if (event.type === "answer") {
    showTraceStatus("");
    $("#elapsed").textContent = duration(event.ms);
    const sources = new Map(event.evidence.map((page) => [page.id, page.title]));
    $("#evidence-count").textContent = sources.size ? `${sources.size} cited ${sources.size === 1 ? "page" : "pages"}` : "";
    $("#answer").innerHTML = event.items.length ? event.items.map((item) => `
      <div class="answer-line"><p>${escapeText(item.text)}</p><div class="citations">
        ${item.citations.map((id) => pageLink(id, sources.get(id) ?? id)).join("")}
      </div></div>`).join("") : '<p class="placeholder">The wiki did not provide enough evidence for an answer.</p>';
  }
}

async function runQuery() {
  const question = $("#question").value.trim();
  const button = $("#run");
  if (!question || !state.meta?.model || button.disabled) return;
  state.querying = true;
  button.disabled = true;
  button.textContent = "Running…";
  $("#evidence-count").textContent = "";
  $("#answer").innerHTML = '<p class="placeholder">Gathering evidence…</p>';
  $("#trace").replaceChildren();
  $("#run-metrics").hidden = true;
  $("#elapsed").textContent = "";
  showTraceStatus("Starting retrieval…", true);
  const started = performance.now();
  const timer = setInterval(() => {
    $("#elapsed").textContent = duration(performance.now() - started);
  }, 200);
  try {
    const last = await stream("/api/query", { question }, queryEvent);
    if (last?.type !== "answer") throw new Error("The retrieval stream ended before an answer arrived.");
  } catch (error) {
    showTraceStatus("Query stopped");
    $("#answer").innerHTML = `<p class="error-text">${escapeText(error.message)}</p>`;
  } finally {
    clearInterval(timer);
    state.querying = false;
    button.disabled = !state.meta?.model;
    button.textContent = "Run query";
  }
}

async function renderDirectory() {
  const request = ++state.request;
  const search = $("#wiki-search").value.trim();
  try {
    const pages = await api(`/api/pages?q=${encodeURIComponent(search)}`);
    if (request !== state.request) return;
    const category = $("#category").value;
    const filtered = category ? pages.filter((page) => page.kind === category) : pages;
    $("#directory").innerHTML = filtered.length ? filtered.map((page) => `
      <button type="button" class="directory-row" data-page="${escapeText(page.id)}">
        <span><strong>${escapeText(page.title)}</strong><small>${escapeText(page.kind)}</small></span>
        <p>${escapeText(page.summary)}</p>
      </button>`).join("") : '<p class="placeholder">No matching pages.</p>';
  } catch (error) {
    if (request === state.request) $("#directory").innerHTML = `<p class="error-text">${escapeText(error.message)}</p>`;
  }
}

function sourceLink(source) {
  let safe;
  try {
    const url = new URL(source.url);
    if (["https:", "http:"].includes(url.protocol)) safe = escapeText(url.href);
  } catch { /* Imported sources have no external URL. */ }
  return safe ? `<a href="${safe}" target="_blank" rel="noreferrer">${escapeText(source.title)}</a>`
    : `<span>${escapeText(source.title)}</span>`;
}

async function openPage(id) {
  const request = ++state.pageRequest;
  const dialog = $("#page-dialog");
  $("#page-content").innerHTML = '<p class="placeholder">Loading page…</p>';
  if (!dialog.open) dialog.showModal();
  try {
    const page = await api(`/api/pages/${encodeURIComponent(id)}`);
    if (request !== state.pageRequest || !dialog.open) return;
    const sources = new Map(page.sources.map((source) => [source.id, source]));
    $("#page-content").innerHTML = `
      <p class="page-kind">${escapeText(page.kind)} · <code>${escapeText(page.id)}</code></p>
      <h2>${escapeText(page.title)}</h2>
      <h3>Facts</h3>${page.facts.map((fact) => `
        <div class="fact"><p>${escapeText(fact.text)}</p>
          <div class="source-name">${escapeText(sources.get(fact.source)?.title)}</div>
          <details><summary>Archived excerpt</summary><pre>${escapeText(fact.quote)}</pre></details>
        </div>`).join("")}
      <h3>Linked pages</h3>
      <div class="citations">${page.related.map((related) => pageLink(related.id, related.title)).join("") || '<span class="placeholder">No linked pages.</span>'}</div>
      <h3>Sources</h3>
      <div class="sources-list">${page.sources.map((source) => `<div>${sourceLink(source)}
        <details><summary>${escapeText(source.kind)}</summary><pre>${escapeText(source.text)}</pre></details></div>`).join("")}</div>
      <h3>Markdown</h3><details><summary>View compiled page</summary><pre>${escapeText(page.markdown)}</pre></details>`;
    dialog.scrollTop = 0;
  } catch (error) {
    if (request === state.pageRequest) $("#page-content").innerHTML = `<p class="error-text">${escapeText(error.message)}</p>`;
  }
}

function compileEvent(event) {
  const target = $("#compile-trace");
  let pages = "";
  if (event.stage === "select") pages = event.pages.map((page) => pageLink(page.id, page.title)).join(" ");
  if (event.stage === "done") pages = event.pages.map((id) => pageLink(id, id)).join(" ");
  traceRow(target, event.label, event.detail ?? "", { detail: pages });
  for (const constraint of event.constraints ?? []) traceRow(target, "Constraint", constraint);
  for (const issue of event.issues ?? []) traceRow(target, issue.type.replaceAll("_", " "), issue.detail);
  if (event.stage === "done") $("#compile-status").hidden = true;
}

async function runCompile() {
  const button = $("#import");
  if (!state.meta?.model || button.disabled) return;
  state.compiling = true;
  button.disabled = true;
  $("#compile-trace").replaceChildren();
  $("#compile-status").hidden = false;
  $("#compile-status").textContent = "Compiling with OpenAI…";
  try {
    const payload = { title: $("#doc-title").value, text: $("#doc-text").value };
    const last = await stream("/api/compile", payload, compileEvent);
    if (last?.stage !== "done") throw new Error("The compilation stream ended before completion.");
    await refreshMeta();
  } catch (error) {
    $("#compile-status").textContent = error.message;
  } finally {
    state.compiling = false;
    button.disabled = !state.meta?.model;
  }
}

async function renderErrors() {
  const target = $("#error-records");
  try {
    const errors = await api("/api/errors");
    target.innerHTML = errors.length ? errors.map((issue) => `
      <article class="issue">
        <strong>${escapeText(issue.type.replaceAll("_", " "))}</strong>
        <span class="issue-state">${issue.status === "closed" ? "Repaired" : "Open"} · ${issue.count} occurrence(s)</span>
        <p>${escapeText(issue.detail)}</p><p>${escapeText(issue.constraint)}</p>
        <span>${issue.page_exists ? pageLink(issue.page, issue.page) : escapeText(issue.page)}</span>
      </article>`).join("") : '<p class="placeholder">No findings yet. Import the sample source to see a link repair.</p>';
  } catch (error) {
    target.innerHTML = `<p class="error-text">${escapeText(error.message)}</p>`;
  }
}

document.addEventListener("click", (event) => {
  const view = event.target.closest("[data-view]");
  if (view) { event.preventDefault(); switchView(view.dataset.view); }
  const page = event.target.closest("[data-page]");
  if (page) void openPage(page.dataset.page);
});

$("#query-form").addEventListener("submit", (event) => { event.preventDefault(); void runQuery(); });
$("#compile-form").addEventListener("submit", (event) => { event.preventDefault(); void runCompile(); });
$("#wiki-search").addEventListener("input", () => void renderDirectory());
$("#category").addEventListener("change", () => void renderDirectory());
$("#close-page").addEventListener("click", () => $("#page-dialog").close());
$("#example").addEventListener("change", (event) => {
  const selected = state.meta?.examples.find((item) => item.id === event.target.value);
  if (selected) {
    $("#question").value = selected.question;
    $("#question").focus();
  }
});
$("#question").addEventListener("input", () => { $("#example").value = ""; });
$("#sample").addEventListener("click", () => {
  if (!state.meta) return;
  $("#doc-title").value = state.meta.sample.title;
  $("#doc-text").value = state.meta.sample.text;
});
void refreshMeta().catch((error) => {
  $("#answer").innerHTML = `<p class="error-text">${escapeText(error.message)}</p>`;
});
