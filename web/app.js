const $ = (id) => document.getElementById(id);
const state = { noise: null, busy: false, film: [], playback: null };

async function api(path, body) {
  const options =
    body === undefined
      ? { cache: "no-store" }
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
          cache: "no-store",
        };
  const res = await fetch(path, options);
  let data = null;
  try {
    data = await res.json();
  } catch (err) {}
  if (!res.ok) {
    throw new Error((data && data.error) || `Request failed (${res.status})`);
  }
  return data;
}

function updateButtons() {
  $("noiseBtn").disabled = state.busy;
  $("generateBtn").disabled = state.busy || !state.noise;
  $("seedInput").disabled = state.busy;
  $("stepsSelect").disabled = state.busy;
}

function stopPlayback() {
  if (state.playback !== null) {
    clearInterval(state.playback);
    state.playback = null;
  }
}

function resetResult(message = "Noise → Create emoji") {
  stopPlayback();
  state.film = [];
  const img = $("resultImg");
  img.hidden = true;
  img.removeAttribute("src");
  $("resultLoader").hidden = true;
  $("resultEmpty").hidden = false;
  $("resultEmpty").textContent = message;
  $("metrics").hidden = true;
  $("downloadLink").hidden = true;
  $("filmstripCard").hidden = true;
  $("filmstrip").innerHTML = "";
}

async function newNoise() {
  if (state.busy) return;
  state.busy = true;
  state.noise = null;
  updateButtons();
  resetResult();

  $("noiseEmpty").hidden = true;
  $("noiseImg").hidden = true;
  $("noiseLoader").hidden = false;
  $("noiseMeta").textContent = "sampling…";

  try {
    const rawSeed = $("seedInput").value.trim();
    const payload = rawSeed === "" ? {} : { seed: Number(rawSeed) };
    const data = await api("/api/noise", payload);

    state.noise = data;
    $("seedInput").value = data.seed;
    $("noiseImg").src = data.preview_png;
    $("noiseImg").hidden = false;
    $("noiseMeta").textContent = `seed ${data.seed}`;
  } catch (err) {
    $("noiseEmpty").hidden = false;
    $("noiseEmpty").textContent = `Could not sample noise: ${err.message}`;
    $("noiseMeta").textContent = "error";
    console.error(err);
  } finally {
    $("noiseLoader").hidden = true;
    state.busy = false;
    updateButtons();
  }
}

function setFrame(index) {
  const frame = state.film[index];
  if (!frame) return;
  $("resultImg").src = frame.png;
  $("resultImg").hidden = false;
  document.querySelectorAll(".frame").forEach((el, i) => {
    el.classList.toggle("active", i === index);
  });
}

function playFrames() {
  stopPlayback();
  let i = 0;
  setFrame(0);
  state.playback = setInterval(() => {
    i += 1;
    setFrame(i);
    if (i >= state.film.length - 1) stopPlayback();
  }, 130);
}

async function generate() {
  if (state.busy || !state.noise) return;
  state.busy = true;
  updateButtons();
  stopPlayback();

  const img = $("resultImg");
  img.hidden = true;
  img.removeAttribute("src");
  $("resultEmpty").hidden = true;
  $("resultLoader").hidden = false;
  $("metrics").hidden = true;
  $("downloadLink").hidden = true;
  $("filmstripCard").hidden = true;

  try {
    const steps = Number($("stepsSelect").value);
    const data = await api("/api/generate", {
      latent_b64: state.noise.latent_b64,
      steps,
    });

    $("resultLoader").hidden = true;
    img.hidden = false;
    img.src = data.final_png;
    $("nnMse").textContent = data.nn_mse.toFixed(3);
    $("timeVal").textContent = `${data.seconds}s`;
    $("metrics").hidden = false;
    $("downloadLink").href = data.final_png;
    $("downloadLink").hidden = false;

    state.film = [
      { label: "z_T · noise", png: state.noise.preview_png },
      ...data.frames.map((frame) => ({
        label: `step ${frame.step}/${data.steps}`,
        png: frame.png,
      })),
    ];

    const strip = $("filmstrip");
    strip.innerHTML = "";
    state.film.forEach((frame, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "frame";
      button.title = frame.label;

      const thumb = document.createElement("img");
      thumb.src = frame.png;
      thumb.alt = frame.label;

      const label = document.createElement("span");
      label.textContent = frame.label;

      button.append(thumb, label);
      button.addEventListener("click", () => {
        stopPlayback();
        setFrame(index);
      });
      strip.appendChild(button);
    });

    $("trajectoryMeta").textContent =
      `${state.film.length} frames · click to inspect`;
    $("filmstripCard").hidden = false;
    playFrames();
  } catch (err) {
    $("resultLoader").hidden = true;
    $("resultEmpty").hidden = false;
    $("resultEmpty").textContent = `Generation failed: ${err.message}`;
    console.error(err);
  } finally {
    state.busy = false;
    updateButtons();
  }
}

async function init() {
  $("noiseBtn").addEventListener("click", () => {
    $("seedInput").value = "";
    newNoise();
  });
  $("generateBtn").addEventListener("click", generate);
  $("seedInput").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !state.busy) newNoise();
  });
  updateButtons();

  try {
    const info = await api("/api/info");
    $("modelBadge").textContent = `epoch ${info.epoch}`;
    $("statusLine").textContent =
      `${(info.params / 1e6).toFixed(1)}M params · ${info.device} · ` +
      info.checkpoint.split("/").slice(-2).join("/");
  } catch (err) {
    $("statusLine").textContent = "model info unavailable";
    console.error(err);
  }

  await newNoise();
}

init();
