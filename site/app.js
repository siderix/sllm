(function () {
  const MODELS = [
    { name: "Gemma 4", size: "E2B", fabric: 25.99, wall: 23.66 },
    { name: "Qwen 3", size: "4B", fabric: 15.82, wall: 15.61 },
    { name: "Gemma 4", size: "E4B", fabric: 13.31, wall: 11.72 },
    { name: "Mistral", size: "7B v0.3", fabric: 9.33, wall: 9.30 },
    { name: "Llama 3", size: "8B", fabric: 8.88, wall: 8.85 },
    { name: "Qwen 3", size: "8B", fabric: 8.68, wall: 8.61 },
    { name: "Mistral", size: "Nemo 12B", fabric: 4.66, wall: 4.58 },
  ];

  const chartEl = document.getElementById("bench-chart");
  const noteEl = document.getElementById("chart-note");
  const buttons = document.querySelectorAll(".seg-btn");
  const maxVal = 26.5;

  function renderChart(metric) {
    if (!chartEl) return;
    chartEl.innerHTML = MODELS.map((m) => {
      const val = m[metric];
      const pct = Math.max(4, (val / maxVal) * 100).toFixed(1);
      return (
        `<div class="bar-row">` +
        `<div class="bar-label">${m.name}<small>| ${m.size}</small></div>` +
        `<div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>` +
        `<div class="bar-val">${val.toFixed(2)} tok/s</div>` +
        `</div>`
      );
    }).join("");
    if (noteEl) {
      noteEl.innerHTML =
        metric === "fabric"
          ? "Showing FPGA fabric decode throughput (<code>REG_CYCLES / 300 MHz</code>)."
          : "Showing end-to-end host wall-clock decode throughput (embedding + FPGA + readback).";
    }
  }

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      renderChart(btn.dataset.metric || "fabric");
    });
  });

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copy || "");
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent || "");
        const orig = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = orig;
        }, 1400);
      } catch (_) {}
    });
  });

  renderChart("fabric");
})();
