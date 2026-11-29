/* Recorded qualitative examples from the paper; this page does not run a model. */
"use strict";
const conditions = {
  noisy: { y: 467, unchanged: "0.932", denoised: "0.840", selected: "denoised", description: "Gaussian noise, severity 2", maximum: "0–2.556 px", explanation: "StableBridge accepts denoising; the observed error falls from 0.932 to 0.840 px." },
  clean: { y: 136, unchanged: "0.497", denoised: "0.508", selected: "unchanged", description: "Clean stereo input", maximum: "0–1.502 px", explanation: "Denoising harms this clean input. StableBridge keeps it unchanged." }
};
const tabs = Array.from(document.querySelectorAll("[data-condition]"));
function setCondition(name) {
  const state = conditions[name];
  tabs.forEach(tab => { const active = tab.dataset.condition === name; tab.setAttribute("aria-selected", String(active)); tab.tabIndex = active ? 0 : -1; });
  document.getElementById("example-panel").setAttribute("aria-labelledby", `tab-${name}`);
  document.getElementById("input-crop").setAttribute("viewBox", `12 ${state.y} 382 190`);
  document.getElementById("input-crop").setAttribute("aria-label", `${state.description} crop`);
  document.getElementById("unchanged-crop").setAttribute("viewBox", `480 ${state.y} 380 190`);
  document.getElementById("denoised-crop").setAttribute("viewBox", `938 ${state.y} 380 190`);
  for (const treatment of ["unchanged", "denoised"]) {
    const selected = treatment === state.selected;
    document.getElementById(`${treatment}-error`).innerHTML = `${state[treatment]} <small>px</small>`;
    document.getElementById(`${treatment}-tile`).classList.toggle("selected", selected);
    document.getElementById(`${treatment}-selection`).hidden = !selected;
  }
  document.getElementById("condition-description").textContent = state.description;
  document.getElementById("scale-maximum").textContent = state.maximum;
  document.getElementById("example-explanation").textContent = state.explanation;
}
tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => setCondition(tab.dataset.condition));
  tab.addEventListener("keydown", event => {
    let next;
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") next = tabs[(index + 1) % tabs.length];
    if (event.key === "Home") next = tabs[0];
    if (event.key === "End") next = tabs[tabs.length - 1];
    if (next) { event.preventDefault(); next.focus(); setCondition(next.dataset.condition); }
  });
});
document.getElementById("copy-citation").addEventListener("click", async () => {
  const citation = document.getElementById("bibtex");
  const button = document.getElementById("copy-citation");
  const status = document.getElementById("copy-status");
  try {
    await navigator.clipboard.writeText(citation.textContent);
    button.textContent = "Copied";
    status.textContent = "BibTeX copied to clipboard.";
    setTimeout(() => { button.textContent = "Copy BibTeX"; }, 2400);
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(citation);
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = "Citation selected. Press Ctrl+C (or Command+C) to copy.";
  }
});
