const formatMetric = (value) => Number(value).toFixed(3);

async function loadResults() {
  try {
    const response = await fetch("artifacts/evaluation.json");
    if (!response.ok) throw new Error("Result file missing");
    const { metrics } = await response.json();
    document.querySelector("#map5095").textContent = formatMetric(metrics.map_50_95);
    document.querySelector("#map50").textContent = formatMetric(metrics.map_50);
    document.querySelector("#precision").textContent = formatMetric(metrics.mean_precision);
    document.querySelector("#recall").textContent = formatMetric(metrics.mean_recall);
  } catch {
    document.querySelector("#result-error").hidden = false;
    document.querySelectorAll(".metric-grid strong").forEach((node) => { node.textContent = "Unavailable"; });
  }
}

async function loadExamples() {
  try {
    const response = await fetch("public/examples/index.json");
    if (!response.ok) throw new Error("Example index missing");
    const examples = await response.json();
    const gallery = document.querySelector("#gallery");
    examples.slice(0, 6).forEach((example) => {
      const figure = document.createElement("figure");
      figure.className = "example";
      const image = document.createElement("img");
      image.src = `public/examples/${example.image}`;
      image.alt = `Held-out road-work scene from ${example.city} with predicted boxes`;
      image.width = 1920;
      image.height = 1080;
      image.loading = "lazy";
      const caption = document.createElement("figcaption");
      const heading = document.createElement("h3");
      heading.textContent = example.city.replaceAll("_", " ");
      const details = document.createElement("p");
      const labels = [...new Set(example.detections.map((item) => item.label))];
      details.textContent = labels.length ? labels.join(", ") : "No detections above the display threshold";
      caption.append(heading, details);
      figure.append(image, caption);
      gallery.append(figure);
    });
  } catch {
    document.querySelector("#gallery-error").hidden = false;
  }
}

loadResults();
loadExamples();

const CLASS_NAMES = [
  "Police Officer", "Police Vehicle", "Cone", "Fence", "Drum", "Barricade",
  "Barrier", "Work Vehicle", "Vertical Panel", "Tubular Marker", "Arrow Board",
  "Bike Lane", "Work Equipment", "Worker", "Other Roadwork Objects",
  "Temporary Traffic Control Message Board", "Temporary Traffic Control Sign",
];

let detectorSession;

function intersectionOverUnion(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return intersection / Math.max(areaA + areaB - intersection, 1e-9);
}

function nonMaximumSuppression(boxes, threshold = 0.45, limit = 100) {
  const ordered = boxes.sort((a, b) => b.score - a.score);
  const selected = [];
  while (ordered.length && selected.length < limit) {
    const candidate = ordered.shift();
    selected.push(candidate);
    for (let index = ordered.length - 1; index >= 0; index -= 1) {
      if (ordered[index].classId === candidate.classId && intersectionOverUnion(candidate, ordered[index]) > threshold) {
        ordered.splice(index, 1);
      }
    }
  }
  return selected;
}

function prepareTensor(image) {
  const size = 640;
  const scale = Math.min(size / image.width, size / image.height);
  const drawWidth = Math.round(image.width * scale);
  const drawHeight = Math.round(image.height * scale);
  const offsetX = Math.floor((size - drawWidth) / 2);
  const offsetY = Math.floor((size - drawHeight) / 2);
  const workCanvas = document.createElement("canvas");
  workCanvas.width = size;
  workCanvas.height = size;
  const context = workCanvas.getContext("2d", { willReadFrequently: true });
  context.fillStyle = "rgb(114, 114, 114)";
  context.fillRect(0, 0, size, size);
  context.drawImage(image, offsetX, offsetY, drawWidth, drawHeight);
  const pixels = context.getImageData(0, 0, size, size).data;
  const values = new Float32Array(3 * size * size);
  for (let pixel = 0; pixel < size * size; pixel += 1) {
    values[pixel] = pixels[pixel * 4] / 255;
    values[size * size + pixel] = pixels[pixel * 4 + 1] / 255;
    values[2 * size * size + pixel] = pixels[pixel * 4 + 2] / 255;
  }
  return { tensor: new globalThis.ort.Tensor("float32", values, [1, 3, size, size]), scale, offsetX, offsetY };
}

function decodeOutput(output, transform, confidenceThreshold = 0.25) {
  const [, channels, anchors] = output.dims;
  const boxes = [];
  for (let anchor = 0; anchor < anchors; anchor += 1) {
    let classId = 0;
    let score = -Infinity;
    for (let classIndex = 4; classIndex < channels; classIndex += 1) {
      const value = output.data[classIndex * anchors + anchor];
      if (value > score) {
        score = value;
        classId = classIndex - 4;
      }
    }
    if (score < confidenceThreshold) continue;
    const cx = output.data[anchor];
    const cy = output.data[anchors + anchor];
    const width = output.data[anchors * 2 + anchor];
    const height = output.data[anchors * 3 + anchor];
    boxes.push({
      classId,
      score,
      x1: (cx - width / 2 - transform.offsetX) / transform.scale,
      y1: (cy - height / 2 - transform.offsetY) / transform.scale,
      x2: (cx + width / 2 - transform.offsetX) / transform.scale,
      y2: (cy + height / 2 - transform.offsetY) / transform.scale,
    });
  }
  return nonMaximumSuppression(boxes);
}

function drawDetections(image, boxes) {
  const canvas = document.querySelector("#inference-canvas");
  const context = canvas.getContext("2d");
  const displayWidth = 960;
  const displayHeight = Math.round(displayWidth * image.height / image.width);
  canvas.width = displayWidth;
  canvas.height = displayHeight;
  const scale = displayWidth / image.width;
  context.drawImage(image, 0, 0, displayWidth, displayHeight);
  context.font = "600 14px ui-sans-serif, system-ui";
  context.lineWidth = 3;
  boxes.forEach((box) => {
    const x = Math.max(0, box.x1 * scale);
    const y = Math.max(0, box.y1 * scale);
    const width = Math.min(displayWidth - x, (box.x2 - box.x1) * scale);
    const height = Math.min(displayHeight - y, (box.y2 - box.y1) * scale);
    const label = `${CLASS_NAMES[box.classId]} ${box.score.toFixed(2)}`;
    const labelWidth = context.measureText(label).width + 12;
    context.strokeStyle = "#e0714f";
    context.fillStyle = "#e0714f";
    context.strokeRect(x, y, width, height);
    context.fillRect(x, Math.max(0, y - 24), labelWidth, 24);
    context.fillStyle = "#17120f";
    context.fillText(label, x + 6, Math.max(16, y - 7));
  });
}

function updateDetectionSummary(boxes) {
  const summary = document.querySelector("#detection-summary");
  const list = document.querySelector("#detection-list");
  list.replaceChildren();
  if (!boxes.length) {
    const item = document.createElement("li");
    item.textContent = "No objects above 0.25 confidence.";
    list.append(item);
  } else {
    boxes.forEach((box) => {
      const item = document.createElement("li");
      item.textContent = `${CLASS_NAMES[box.classId]}, ${box.score.toFixed(2)} confidence`;
      list.append(item);
    });
  }
  summary.hidden = false;
}

function clearInferenceOutput() {
  const canvas = document.querySelector("#inference-canvas");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  document.querySelector("#empty-canvas").hidden = false;
  document.querySelector("#detection-summary").hidden = true;
  document.querySelector("#detection-list").replaceChildren();
}

document.querySelector("#image-input").addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;
  const status = document.querySelector("#inference-status");
  const empty = document.querySelector("#empty-canvas");
  clearInferenceOutput();
  status.textContent = "Loading the model and preparing the image.";
  let objectUrl;
  try {
    if (!detectorSession) {
      globalThis.ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
      detectorSession = await globalThis.ort.InferenceSession.create("model/workzone-evidence.onnx", { executionProviders: ["wasm"] });
    }
    const image = new Image();
    objectUrl = URL.createObjectURL(file);
    image.src = objectUrl;
    await image.decode();
    const prepared = prepareTensor(image);
    const started = performance.now();
    const outputMap = await detectorSession.run({ [detectorSession.inputNames[0]]: prepared.tensor });
    const output = outputMap[detectorSession.outputNames[0]];
    const boxes = decodeOutput(output, prepared);
    drawDetections(image, boxes);
    updateDetectionSummary(boxes);
    empty.hidden = true;
    status.textContent = `${boxes.length} detections above 0.25 confidence. Model execution took ${Math.round(performance.now() - started)} ms.`;
  } catch {
    clearInferenceOutput();
    status.textContent = "The browser model could not run. Try a current desktop browser or inspect the saved examples below.";
  } finally {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
  }
});

