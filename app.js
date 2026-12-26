const RATE = 16000;
const [status, record, file, output, stats] = ["status", "record", "file", "text", "stats"].map(id => document.getElementById(id));
const worker = new Worker("worker.js", { type: "module" });
let active = { phase: "loading" };

function transition(session, phase) {
  if (active !== session) return;
  session.phase = phase;
  record.disabled = phase !== "idle" && phase !== "recording";
  file.disabled = phase !== "idle";
  record.textContent = phase === "recording" ? "Stop" : "Record";
}

function acquire(phase) {
  if (active.phase !== "idle") return null;
  active = {};
  transition(active, phase);
  return active;
}

function stopTracks(session) {
  session.stream?.getTracks().forEach(track => track.stop());
}

async function release(session) {
  stopTracks(session);
  const context = session.context;
  session.context = null;
  if (context && context.state !== "closed") await context.close();
}

function fatal(message) {
  const previous = active;
  active = {};
  transition(active, "failed");
  status.textContent = `${message.replace(/\.?$/, ".")} Reload the page to try again.`;
  release(previous).catch(error => { status.textContent = error.message; });
}

worker.onmessage = ({ data }) => {
  if (data.type === "error") return fatal(data.message);
  if (data.type === "ready") {
    if (active.phase !== "loading") return;
    status.textContent = `Model loaded: ${(data.bytes / 1e6).toFixed(1)} MB in ${data.loadSeconds.toFixed(1)} s.`;
    transition(active, "idle");
    return;
  }
  if (!["recording", "stopping", "draining"].includes(active.phase)) return;
  output.textContent = data.text;
  stats.textContent = `${data.seconds.toFixed(1)} s of audio, recognized in ${data.busy.toFixed(1)} s ` +
    `(${(data.seconds / data.busy).toFixed(1)}x faster than real time, one CPU thread).`;
  if (data.type === "done" && active.phase === "draining") transition(active, "idle");
};
worker.onerror = event => fatal(event.message || "The worker failed to start.");
worker.postMessage({ type: "load" });

const send = samples => worker.postMessage({ type: "audio", samples }, [samples.buffer]);

function begin() {
  output.textContent = stats.textContent = "";
  worker.postMessage({ type: "start" });
}

function finish(session) {
  if (session !== active) return;
  transition(session, "draining");
  worker.postMessage({ type: "stop" });
}

file.onchange = async () => {
  const [chosen] = file.files;
  file.value = "";
  if (!chosen) return;
  const session = acquire("decoding");
  if (!session) return;
  try {
    let buffer;
    try {
      session.context = new AudioContext({ sampleRate: RATE });
      buffer = await session.context.decodeAudioData(await chosen.arrayBuffer());
    } finally {
      await release(session);
    }
    if (session !== active) return;
    const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
    const audio = channels[0].map((value, n) => channels.reduce((sum, channel) => sum + channel[n], 0) / channels.length);
    begin();
    for (let from = 0; from < audio.length; from += RATE) send(audio.slice(from, from + RATE));
    finish(session);
  } catch (error) {
    if (session !== active) return;
    status.textContent = `Could not read ${chosen.name}: ${error.message}`;
    transition(session, "idle");
  }
};

async function stop(session) {
  transition(session, "stopping");
  stopTracks(session); // Release the device before waiting for the worklet to flush.
  let timer;
  try {
    session.capture.port.postMessage("stop");
    await Promise.race([session.finished, new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error("Microphone flush timed out")), 3000);
    })]);
  } finally {
    clearTimeout(timer);
    await release(session);
  }
  finish(session);
}

record.onclick = async () => {
  if (active.phase === "recording") {
    const session = active;
    try {
      await stop(session);
    } catch (error) {
      if (session === active) fatal(error.message);
    }
    return;
  }
  const session = acquire("requesting");
  if (!session) return;
  try {
    session.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
    if (session !== active) return;
    const context = session.context = new AudioContext();
    await context.audioWorklet.addModule("capture.js");
    if (session !== active) return;
    const source = context.createMediaStreamSource(session.stream);
    const capture = session.capture = new AudioWorkletNode(context, "capture");
    session.finished = new Promise(resolve => {
      capture.port.onmessage = ({ data }) => {
        if (!data) resolve();
        else if (active === session) send(data);
      };
    });
    source.connect(capture).connect(context.destination);
    begin();
    transition(session, "recording");
  } catch (error) {
    if (session === active) status.textContent = `No microphone: ${error.message}`;
  } finally {
    if (session !== active || session.phase !== "recording") {
      await release(session);
      transition(session, "idle");
    }
  }
};
