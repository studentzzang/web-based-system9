// Measure actual Explorer canvas completion in a headless Chromium browser.
const [port, base, ...recordings] = process.argv.slice(2);
const modes = ["stft", "logmel", "lofar", "demon"];

async function main() {
  const tabs = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const ws = new WebSocket(tabs.find(tab => tab.type === "page").webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, {once: true});
    ws.addEventListener("error", reject, {once: true});
  });
  let nextId = 0;
  const pending = new Map();
  ws.addEventListener("message", event => {
    const response = JSON.parse(event.data);
    const request = pending.get(response.id);
    if (!request) return;
    pending.delete(response.id);
    if (response.error) request.reject(new Error(response.error.message));
    else request.resolve(response.result);
  });
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++nextId;
    pending.set(id, {resolve, reject});
    ws.send(JSON.stringify({id, method, params}));
  });
  const evaluate = async expression => {
    const result = await call("Runtime.evaluate", {expression, awaitPromise: true, returnByValue: true});
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
    return result.result.value;
  };
  const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
  const results = [];
  try {
    await call("Network.enable");
    await call("Network.setCacheDisabled", {cacheDisabled: true});
    for (const path of recordings) {
      for (let repeat = 1; repeat <= 2; repeat++) {
        const url = base + "/explorer?benchmark=" + repeat;
        await call("Page.navigate", {url});
        let ready = false;
        for (let i = 0; i < 200; i++) {
          try {
            ready = await evaluate(`location.href===${JSON.stringify(url)} && document.readyState==='complete' && typeof panels!=='undefined'`);
            if (ready) break;
          } catch {}
          await sleep(50);
        }
        if (!ready) throw new Error("Explorer did not load");
        for (const mode of modes) {
          const measurement = await evaluate(`(async () => {
            const mode = ${JSON.stringify(mode)};
            const path = ${JSON.stringify(path)};
            const status = document.getElementById("stft-status-a");
            const canvas = document.getElementById("spectrogram-a");
            const begin = performance.now();
            if (mode === "stft") {
              document.getElementById("path-a").value = path;
              document.getElementById("load-a").requestSubmit();
            } else {
              document.querySelector('[data-spectrum-mode="' + mode + '"]').click();
            }
            while (performance.now() - begin < 15000) {
              if (status.dataset.error === "true") throw new Error(status.textContent);
              if (panels[0].plotVisible && status.textContent.includes("×") &&
                  canvas.getAttribute("aria-label").startsWith(MODES[mode].label + " ·")) {
                await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
                const endpoint = mode === "stft" ? "/api/stft" : "/api/recordings/spectrogram";
                const request = performance.getEntriesByType("resource").filter(e =>
                  new URL(e.name).pathname === endpoint && e.startTime >= begin).at(-1);
                if (!request) throw new Error("No HTTP request recorded");
                return {browser_sec: (performance.now() - begin)/1000,
                        request_sec: request.duration/1000,
                        pixel_alpha: canvas.getContext("2d").getImageData(100,40,1,1).data[3]};
              }
              await new Promise(r => requestAnimationFrame(r));
            }
            throw new Error("Canvas timed out: " + status.textContent);
          })()`);
          results.push({path, repeat, mode, ...measurement});
        }
        // Allow the parallel recording metrics and waveform to finish before navigating.
        for (let i = 0; i < 2400; i++) {
          const done = await evaluate(`!document.getElementById("analysis-status-a").textContent.includes("중입니다") &&
            !document.getElementById("wave-status-a").textContent.includes("중입니다")`);
          if (done) break;
          await sleep(50);
        }
      }
    }
    console.log(JSON.stringify(results));
  } finally {
    ws.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
