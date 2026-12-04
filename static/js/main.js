// Demo tabs and BibTeX copy button.
document.addEventListener("DOMContentLoaded", () => {
  const tabs = document.querySelectorAll("[data-demo-tab]");
  const panels = document.querySelectorAll("[data-demo-panel]");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const id = tab.dataset.demoTab;
      tabs.forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
      panels.forEach((p) => {
        const on = p.dataset.demoPanel === id;
        p.hidden = !on;
        const v = p.querySelector("video");
        if (!v) return;
        if (on) v.play().catch(() => {});
        else v.pause();
      });
    });
  });

  const copy = document.getElementById("copy-bibtex");
  if (copy) {
    copy.addEventListener("click", async () => {
      const text = document.getElementById("bibtex").textContent;
      try {
        await navigator.clipboard.writeText(text);
        copy.textContent = "Copied";
      } catch {
        copy.textContent = "Copy failed";
      }
      setTimeout(() => (copy.textContent = "Copy"), 1500);
    });
  }
});
