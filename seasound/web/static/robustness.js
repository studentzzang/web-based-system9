const experimentForm = document.getElementById("experiment-form");
const experimentButton = document.getElementById("experiment-submit");
const experimentStatus = document.getElementById("experiment-status");
const experimentAvailable = !experimentButton.disabled;

experimentForm.addEventListener("submit", (event) => {
  if (experimentButton.disabled) {
    event.preventDefault();
    return;
  }
  experimentButton.disabled = true;
  experimentButton.textContent = "분석 중…";
  experimentStatus.hidden = false;
  experimentStatus.textContent = "녹음과 잡음을 섞고 네 조건을 분석하고 있습니다. 완료되면 결과가 열립니다.";
});

window.addEventListener("pageshow", (event) => {
  if (!event.persisted) return;
  experimentButton.disabled = !experimentAvailable;
  experimentButton.textContent = "실험 실행";
  experimentStatus.hidden = true;
  experimentStatus.textContent = "";
});

for (const comparison of document.querySelectorAll("[data-comparison]")) {
  const selector = comparison.querySelector("[data-snr-select]");
  const audio = comparison.querySelector("[data-comparison-audio]");
  const graphs = comparison.querySelectorAll("[data-comparison-graph]");
  const labels = comparison.querySelectorAll("[data-snr-label]");
  const conditions = comparison.querySelectorAll("[data-condition]");
  selector.addEventListener("change", () => {
    const option = selector.selectedOptions[0];
    audio.src = option.dataset.audio;
    for (const graph of graphs) {
      graph.src = option.dataset[graph.dataset.comparisonGraph];
    }
    for (const label of labels) {
      label.textContent = "기준 SNR " + option.textContent.trim();
    }
    for (const condition of conditions) {
      condition.hidden = condition.dataset.condition !== option.value;
    }
  });
}
