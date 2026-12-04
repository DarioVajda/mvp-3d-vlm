// BibTeX copy button.
document.addEventListener("DOMContentLoaded", () => {
  const copy = document.getElementById("copy-bibtex");
  if (!copy) return;
  copy.addEventListener("click", async () => {
    const text = document.getElementById("bibtex-text").textContent;
    try {
      await navigator.clipboard.writeText(text);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Copy failed";
    }
    setTimeout(() => (copy.textContent = "Copy"), 1500);
  });
});
