"use strict";

const $ = (id) => document.getElementById(id);
const all = [];
const drafts = new Map();
const statusText = { pending: "To label", labeled: "Labeled", skipped: "Skipped" };
const collectionText = { test: "4-second test", pilot: "Short pilot", comparison: "Scicom vs GipFormer" };
const modelNames = { gipformer: "GipFormer", scicom: "Scicom Malaysian" };
const edges = Array.from(document.querySelectorAll("[data-edge]"));
const audio = $("audio");
const editor = $("label-text");
let current = null;
let draft = null;
let requestedId = null;
let saving = false;

async function request(path, options) {
    const response = await fetch(path, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Request failed");
    return result;
}

function stamp(value) {
    const minutes = Math.floor(value / 60);
    return minutes + ":" + (value % 60).toFixed(2).padStart(5, "0");
}

function inCollection() {
    const collection = $("collection").value;
    return all.filter((clip) => !collection || clip.collection === collection);
}

function reviewClips() {
    const language = $("language").value;
    const floor = $("review-floor").valueAsNumber;
    const cutoff = $("review-cutoff").valueAsNumber;
    const useRange = $("review-only").checked;
    return inCollection().filter((clip) =>
        (!language || clip.language_id === language) &&
        (!useRange || (clip.score !== null && clip.score >= floor && clip.score < cutoff)));
}

function visibleClips() {
    const status = $("queue-status").value;
    return reviewClips().filter((clip) => !status || clip.status === status);
}

function updateLanguages() {
    const select = $("language");
    const previous = select.value;
    const languages = new Map(inCollection().map((clip) => [clip.language_id, clip.language]));
    const options = [...languages].sort((a, b) => a[1].localeCompare(b[1]));
    select.replaceChildren(new Option("All languages", ""), ...options.map(([id, name]) => new Option(name, id)));
    select.value = languages.has(previous) ? previous : "";
}

function renderQueue() {
    const clips = visibleClips();
    const progressClips = reviewClips();
    const labeled = progressClips.filter((clip) => clip.status === "labeled").length;
    $("progress").max = progressClips.length || 1;
    $("progress").value = labeled;
    $("progress-text").textContent = `${labeled} of ${progressClips.length} labeled`;
    const list = $("queue-list");
    const scroll = list.scrollTop;
    const items = clips.map((clip) => {
        const item = document.createElement("li");
        const button = document.createElement("button");
        button.type = "button";
        button.setAttribute("aria-current", String(current?.id === clip.id));
        const line = document.createElement("span");
        line.className = "queue-line";
        const lang = document.createElement("span");
        lang.textContent = clip.language;
        const status = document.createElement("span");
        status.className = `queue-status ${clip.status}`;
        status.textContent = statusText[clip.status];
        line.append(lang, status);
        const detail = document.createElement("span");
        detail.className = "queue-detail";
        const score = clip.score === null ? "No match" : `Score ${clip.score.toFixed(3)}`;
        detail.textContent = `${stamp(clip.start)} · ${(clip.end - clip.start).toFixed(2)} s · ${score}`;
        button.append(line, detail);
        button.addEventListener("click", () => openClip(clip.id));
        item.append(button);
        return item;
    });
    list.replaceChildren(...items);
    list.scrollTop = scroll;
    const index = clips.findIndex((clip) => clip.id === current?.id);
    $("prev").disabled = index <= 0;
    $("next").disabled = index < 0 || index === clips.length - 1;
}

function notify(message, error = false) {
    const element = $("save-message");
    element.textContent = message;
    element.classList.toggle("error", error);
}

function showEmpty(message) {
    current = null;
    requestedId = null;
    $("workspace").hidden = true;
    $("empty").hidden = false;
    $("empty-message").textContent = message;
    audio.pause();
    renderQueue();
}

function selectedText() {
    return current.words.slice(draft.start, draft.end).join(" ");
}

function renderWords() {
    const { start, end, radius } = draft;
    const from = Math.max(0, start - radius);
    const to = Math.min(current.words.length, end + radius);
    const elements = [];
    for (let i = from; i < to; i += 1) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = current.words[i];
        const marked = i >= start && i < end;
        button.setAttribute("aria-pressed", String(marked));
        button.dataset.wordIndex = i;
        button.classList.toggle("edge-start", marked && i === start);
        button.classList.toggle("edge-end", marked && i === end - 1);
        button.title = marked ? "Trim selection at this word" : "Extend selection to this word";
        elements.push(button);
    }
    $("words").replaceChildren(...elements);
    if (!elements.length) $("words").textContent = "No article words available.";
    edges[0].disabled = start === 0;
    edges[1].disabled = start === end;
    edges[2].disabled = end === current.words.length;
    edges[3].disabled = start === end;
    $("more").disabled = from === 0 && to === current.words.length;
}

function renderEditor() {
    editor.value = draft.text;
    $("edit-note").textContent = draft.edited
        ? "Manual edits are kept while you change the selection."
        : "Edit the text to match exactly what you hear.";
}

function setSelection(start, end) {
    draft.start = start;
    draft.end = end;
    if (!draft.edited) draft.text = selectedText();
    renderWords();
    renderEditor();
}

function setStatus(status) {
    $("clip-status").textContent = statusText[status];
    $("clip-status").className = `status-label ${status}`;
}

function renderComparison() {
    $("comparison").hidden = !current.models;
    if (!current.models) return;
    $("human-reference").hidden = !current.human_transcript;
    $("human-text").textContent = current.human_transcript || "";
    const cards = Object.entries(current.models).map(([key, value]) => {
        const card = document.createElement("article");
        card.className = "model-card";
        card.classList.toggle("active", draft.model === key);
        const header = document.createElement("header");
        const name = document.createElement("h4");
        name.textContent = modelNames[key];
        const score = document.createElement("span");
        score.className = "model-score";
        score.textContent = value.score === null ? "No match" : `Score ${value.score.toFixed(3)}`;
        header.append(name, score);
        const details = document.createElement("dl");
        for (const [label, text] of [
            ["ASR output", value.hypothesis || "No ASR text"],
            ["Closest VOV4 passage", value.passage || "No passage found"],
        ]) {
            const title = document.createElement("dt");
            title.textContent = label;
            const line = document.createElement("dd");
            line.textContent = text;
            details.append(title, line);
        }
        const use = document.createElement("button");
        use.type = "button";
        use.className = "button subtle";
        use.dataset.useModel = key;
        use.textContent = draft.model === key ? "Selected passage" : "Use passage";
        use.disabled = !value.selection || draft.model === key;
        use.addEventListener("click", () => {
            draft.model = key;
            draft.edited = false;
            setSelection(...value.selection);
            renderComparison();
        });
        card.append(header, details, use);
        return card;
    });
    $("model-cards").replaceChildren(...cards);
    const model = current.models[draft.model];
    $("match-note").textContent = model?.selection
        ? `${modelNames[draft.model]} candidate highlighted · Match score ${model.score.toFixed(3)}`
        : "No match proposed. Select words from the article or enter your own.";
}

async function openClip(id, message = "") {
    if (!id || (current?.id === id && !message)) return;
    requestedId = id;
    try {
        const row = await request("/api/clip/" + encodeURIComponent(id));
        if (requestedId !== id) return;
        current = row;
        if (!drafts.has(id)) {
            const [from, to] = row.selection;
            const start = row.label?.word_start ?? from;
            const end = row.label?.word_end ?? to;
            const selection = row.words.slice(start, end).join(" ");
            const text = row.label?.text || selection;
            drafts.set(id, { start, end, text, edited: text !== selection, radius: 10, model: row.preferred_model });
        }
        draft = drafts.get(id);
        $("clip-collection").textContent = collectionText[row.collection];
        $("clip-title").textContent = row.collection === "test" ? row.language : `${row.language} · ${row.name}`;
        $("clip-details").textContent = `${stamp(row.start)}–${stamp(row.end)} in recording · ${(row.end - row.start).toFixed(2)} s`;
        const score = row.score === null ? "" : ` · Match score ${row.score.toFixed(2)}`;
        $("match-note").textContent = row.has_match ? "Best candidate highlighted" + score : "No match proposed. Select words from the article or enter your own.";
        $("asr-text").textContent = row.pseudo_transcript || "No ASR text for this clip.";
        $("asr-details").hidden = Boolean(row.models);
        $("source-link").href = row.source_url;
        audio.pause();
        audio.src = "/audio/" + encodeURIComponent(id);
        audio.playbackRate = Number($("rate").value);
        setStatus(row.label?.status || "pending");
        $("empty").hidden = true;
        $("workspace").hidden = false;
        renderWords();
        renderEditor();
        renderComparison();
        renderQueue();
        notify(message);
    } catch (error) {
        if (requestedId === id) showEmpty(error.message);
    }
}

function applyFilters() {
    const clips = visibleClips();
    renderQueue();
    if (!clips.length) {
        showEmpty("No clips match these filters.");
    } else if (!clips.some((clip) => clip.id === current?.id)) {
        openClip(clips[0].id);
    } else {
        requestedId = current.id;
    }
}

function navigate(direction) {
    const clips = visibleClips();
    const index = clips.findIndex((clip) => clip.id === current?.id);
    if (index >= 0 && clips[index + direction]) openClip(clips[index + direction].id);
}

async function save(status) {
    if (!current || saving) return;
    const id = current.id;
    const index = visibleClips().findIndex((clip) => clip.id === id);
    if (status === "labeled" && !draft.text.trim()) {
        notify("Enter a transcript before saving.", true);
        editor.focus();
        return;
    }
    saving = true;
    $("save").disabled = true;
    $("skip").disabled = true;
    notify("Saving…");
    try {
        const result = await request("/api/label/" + encodeURIComponent(id), {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ status, text: draft.text, word_start: draft.start, word_end: draft.end }),
        });
        all.find((clip) => clip.id === id).status = status;
        renderQueue();
        if (current?.id !== id) return;
        current.label = result;
        setStatus(status);
        const clips = visibleClips();
        const remaining = clips.filter((clip) => clip.status === "pending" && clip.id !== id);
        const next = clips.slice(Math.max(0, index + (clips.some((clip) => clip.id === id) ? 1 : 0)))
            .find((clip) => clip.status === "pending" && clip.id !== id) || remaining[0];
        const message = status === "labeled" ? "Transcript saved." : "Clip skipped.";
        if (next) openClip(next.id, message);
        else notify(message);
    } catch (error) {
        notify(error.message, true);
    } finally {
        saving = false;
        $("save").disabled = false;
        $("skip").disabled = false;
    }
}

function play(replay = false) {
    if (!current) return;
    if (replay) audio.currentTime = 0;
    if (!replay && !audio.paused) audio.pause();
    else audio.play().catch(() => notify("Playback could not start. Try the audio player's Play button.", true));
}

$("words").addEventListener("click", (event) => {
    const selected = event.target.closest("[data-word-index]");
    if (!selected) return;
    const i = Number(selected.dataset.wordIndex);
    const { start, end } = draft;
    if (start === end) setSelection(i, i + 1);
    else if (i < start) setSelection(i, end);
    else if (i >= end) setSelection(start, i + 1);
    else if (i - start <= end - i - 1) setSelection(i + 1, end);
    else setSelection(start, i);
    $("words").querySelector(`[data-word-index="${i}"]`)?.focus();
});
for (const edge of edges) {
    edge.addEventListener("click", () => {
        const { start, end } = draft;
        const bounds = {
            "left-add": [start - 1, end], "left-drop": [start + 1, end],
            "right-add": [start, end + 1], "right-drop": [start, end - 1],
        };
        setSelection(...bounds[edge.dataset.edge]);
    });
}
$("reset").addEventListener("click", () => {
    draft.edited = false;
    draft.radius = 10;
    draft.model = current.preferred_model;
    setSelection(...current.selection);
    renderComparison();
});
$("use-selection").addEventListener("click", () => {
    draft.edited = false;
    draft.text = selectedText();
    renderEditor();
});
$("more").addEventListener("click", () => { draft.radius += 10; renderWords(); });
editor.addEventListener("input", () => {
    draft.text = editor.value;
    draft.edited = draft.text !== selectedText();
    $("edit-note").textContent = draft.edited ? "Manual edits are kept while you change the selection." : "Edit the text to match exactly what you hear.";
});
$("replay").addEventListener("click", () => play(true));
$("rate").addEventListener("change", () => { audio.playbackRate = Number($("rate").value); });
$("loop").addEventListener("change", () => { audio.loop = $("loop").checked; });
$("prev").addEventListener("click", () => navigate(-1));
$("next").addEventListener("click", () => navigate(1));
$("save").addEventListener("click", () => save("labeled"));
$("skip").addEventListener("click", () => save("skipped"));
$("collection").addEventListener("change", () => { updateLanguages(); applyFilters(); });
$("language").addEventListener("change", applyFilters);
$("queue-status").addEventListener("change", applyFilters);
$("review-only").addEventListener("change", () => {
    $("review-floor").disabled = !$("review-only").checked;
    $("review-cutoff").disabled = !$("review-only").checked;
    applyFilters();
});
const floorInput = $("review-floor");
const cutoffInput = $("review-cutoff");
for (const input of [floorInput, cutoffInput]) {
    input.addEventListener("change", () => {
        const candidate = Number.isFinite(input.valueAsNumber) ? input.valueAsNumber : Number(input.defaultValue);
        const min = input === floorInput ? 0 : floorInput.valueAsNumber;
        const max = input === floorInput ? cutoffInput.valueAsNumber : 1;
        input.value = Math.max(min, Math.min(max, candidate)).toFixed(2);
        applyFilters();
    });
}
document.addEventListener("keydown", (event) => {
    if (!current) return;
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        save("labeled");
    } else if (event.code === "Space" && !event.target.closest?.("textarea, input, button, select, a, audio, summary")) {
        event.preventDefault();
        play();
    }
});

request("/api/clips").then((items) => {
    all.push(...items);
    const comparison = $("collection").querySelector('option[value="comparison"]');
    comparison.hidden = !items.some((clip) => clip.collection === "comparison");
    if (!comparison.hidden && new URLSearchParams(location.search).get("collection") === "comparison") {
        $("collection").value = "comparison";
    }
    updateLanguages();
    applyFilters();
}).catch((error) => showEmpty(error.message));
