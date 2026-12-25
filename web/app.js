const RATE = 16000;
const [status, record, file, output, stats] = ["status", "record", "file", "text", "stats"].map((id) => document.getElementById(id));
const worker = new Worker("worker.js", { type: "module" });
let microphone;  // what stops the recording, while there is one

const idle = (ready) => {
  record.disabled = !ready;
  file.disabled = !ready;
  record.textContent = "Record";
};

worker.onmessage = ({ data }) => {
  if (data.type === "ready") {
    status.textContent = `Model loaded: ${(data.bytes / 1e6).toFixed(1)} MB in ${data.loadSeconds.toFixed(1)} s.`;
    idle(true);
  } else if (data.type === "error") {
    status.textContent = data.message;
  } else {
    output.textContent = data.text;
    stats.textContent = `${data.seconds.toFixed(1)} s of audio, recognized in ${data.busy.toFixed(1)} s ` +
      `(${(data.seconds / data.busy).toFixed(1)}x faster than real time, one CPU thread).`;
    if (data.type === "done") idle(true);
  }
};
worker.onerror = (event) => { status.textContent = event.message || "The worker failed to start."; };
worker.postMessage({ type: "load" });

const send = (samples) => worker.postMessage({ type: "audio", samples }, [samples.buffer]);

function begin() {
  output.textContent = "";
  stats.textContent = "";
  worker.postMessage({ type: "start" });
}

file.onchange = async () => {
  const [chosen] = file.files;
  if (!chosen) return;
  record.disabled = file.disabled = true;
  try {
    const context = new AudioContext({ sampleRate: RATE });  // decodeAudioData resamples to the context's rate
    const buffer = await context.decodeAudioData(await chosen.arrayBuffer());
    await context.close();
    const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
    const audio = channels[0].map((value, n) => channels.reduce((sum, channel) => sum + channel[n], 0) / channels.length);
    begin();
    for (let from = 0; from < audio.length; from += RATE) send(audio.slice(from, from + RATE));  // text grows as it goes
    worker.postMessage({ type: "stop" });
  } catch (error) {
    status.textContent = `Could not read ${chosen.name}: ${error.message}`;
    idle(true);
  }
  file.value = "";
};

/** Starts the microphone and returns the function that stops it. */
async function listen() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
  const context = new AudioContext();  // at the device's own rate; capture.js resamples
  await context.audioWorklet.addModule("capture.js");
  const source = context.createMediaStreamSource(stream);
  const capture = new AudioWorkletNode(context, "capture");
  const finished = new Promise((resolve) => {
    capture.port.onmessage = ({ data }) => (data ? send(data) : resolve());
  });
  begin();
  source.connect(capture).connect(context.destination);  // the node only runs when connected; it outputs silence
  return async () => {
    capture.port.postMessage("stop");
    await finished;
    stream.getTracks().forEach((track) => track.stop());
    await context.close();
    worker.postMessage({ type: "stop" });
  };
}

record.onclick = async () => {
  record.disabled = true;
  if (microphone) {
    const stop = microphone;
    microphone = undefined;
    await stop();
    return;
  }
  try {
    microphone = await listen();
    file.disabled = true;
    record.textContent = "Stop";
    record.disabled = false;
  } catch (error) {
    status.textContent = `No microphone: ${error.message}`;
    idle(true);
  }
};
