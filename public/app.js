const byId = (id) => document.getElementById(id);
const percent = (value) => (value * 100).toFixed(1) + "%";
const CLASSES = ["fire", "smoke", "normal"];
const VERDICTS = {
  fire: "Fire in this photo",
  smoke: "Smoke, but no clear fire",
  normal: "Looks normal",
};

/* ---------- checking a photo ---------- */

// Shrinks big phone photos before sending, because the server accepts about 4 MB.
async function shrink(file) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, 800 / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const context = canvas.getContext("2d");
  context.fillStyle = "#fff";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return canvas;
}

let latest = 0;

async function checkPhoto(file) {
  const turn = ++latest;   // if a newer photo is chosen, older answers are ignored
  byId("error").textContent = "";
  let canvas;
  try {
    canvas = await shrink(file);
  } catch {
    byId("error").textContent = "That file is not a photo this browser can open. Try a JPG or PNG.";
    return;
  }
  if (turn !== latest) return;

  byId("photo").src = canvas.toDataURL("image/jpeg", 0.92);
  byId("photo").hidden = false;
  byId("empty").hidden = true;
  const tiny = byId("tiny").getContext("2d");
  tiny.imageSmoothingQuality = "high";
  tiny.drawImage(canvas, 0, 0, 64, 64);
  byId("seen").hidden = false;
  clearAnswer("Checking…");

  const blob = await new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.92));
  const form = new FormData();
  form.append("photo", blob, "photo.jpg");
  try {
    const response = await fetch("/api/predict", { method: "POST", body: form });
    const answer = await response.json();
    if (turn !== latest) return;
    if (!response.ok) throw new Error(answer.error);
    showAnswer(answer);
  } catch (error) {
    if (turn !== latest) return;
    clearAnswer("No answer");
    byId("error").textContent = "The detector could not check this photo. Please try again.";
    console.log(error);
  }
}

function clearAnswer(text) {
  byId("detector").dataset.state = "idle";
  byId("verdict").textContent = text;
  byId("arcs").innerHTML = "";
  document.querySelectorAll("#chances dd").forEach((cell) => (cell.textContent = "–"));
}

function showAnswer(chances) {
  const best = CLASSES.reduce((a, b) => (chances[a] >= chances[b] ? a : b));
  byId("detector").dataset.state = best;
  byId("verdict").textContent =
    chances[best] < 0.6 ? `Not sure, maybe ${best}` : VERDICTS[best];

  // The ring is split between the three classes by their chances.
  const around = 2 * Math.PI * 150;
  let start = 0;
  byId("arcs").innerHTML = CLASSES.map((name) => {
    const arc = `<circle cx="200" cy="200" r="150" stroke="var(--${name})"
      stroke-dasharray="${chances[name] * around} ${around}"
      transform="rotate(${start * 360 - 90} 200 200)"/>`;
    start += chances[name];
    document.querySelector(`#chances [data-class="${name}"] dd`).textContent = percent(chances[name]);
    return arc;
  }).join("");
}

byId("file").addEventListener("change", (event) => {
  if (event.target.files[0]) checkPhoto(event.target.files[0]);
  event.target.value = "";
});
const detector = byId("detector");
document.addEventListener("dragover", (event) => { event.preventDefault(); detector.classList.add("over"); });
document.addEventListener("dragleave", () => detector.classList.remove("over"));
document.addEventListener("drop", (event) => {
  event.preventDefault();
  detector.classList.remove("over");
  if (event.dataTransfer.files[0]) checkPhoto(event.dataTransfer.files[0]);
});

byId("vents").innerHTML = Array.from({ length: 46 }, (_, i) =>
  `<line x1="200" y1="18" x2="200" y2="30" transform="rotate(${i * 7.5 + 191.25} 200 200)"/>`).join("");

/* ---------- training results ---------- */

function lossChart(title, history, top) {
  const x = (i) => 34 + (i / Math.max(1, history.length - 1)) * 256;
  const y = (loss) => 190 - (loss / top) * 150;
  const line = (key) => history.map((row, i) => `${x(i)},${y(row[key])}`).join(" ");
  const ticks = [0, top / 2, top].map((value) =>
    `<line x1="34" x2="290" y1="${y(value)}" y2="${y(value)}"/>
     <text x="28" y="${y(value) + 4}" text-anchor="end">${value.toFixed(1)}</text>`).join("");
  return `<svg viewBox="0 0 300 215" role="img" aria-label="${title}: train and validation loss per epoch">
    <text class="title" x="0" y="16">${title}</text>${ticks}
    <polyline class="line-train" points="${line("train_loss")}"/>
    <polyline class="line-val" points="${line("val_loss")}"/>
    <text x="34" y="209">epoch 1</text>
    <text x="290" y="209" text-anchor="end">epoch ${history.length}</text></svg>`;
}

async function showResults() {
  const results = await (await fetch("/api/results")).json();
  byId("summary").textContent =
    `The final model was right on ${percent(results.test_accuracy)} of ${results.photos.test} test photos ` +
    `it had never seen. It learned from ${results.photos.train.toLocaleString("en")} training photos.`;

  const losses = [...results.baseline_history, ...results.final_history]
    .flatMap((row) => [row.train_loss, row.val_loss]);
  const top = Math.ceil(Math.max(...losses) * 5) / 5;
  byId("curves").innerHTML =
    lossChart("Baseline", results.baseline_history, top) +
    lossChart("Final model", results.final_history, top);

  byId("matrix").innerHTML =
    `<tr><th>real class</th>${results.classes.map((name) => `<th>said ${name}</th>`).join("")}</tr>` +
    results.confusion_matrix.map((row, i) =>
      `<tr><th>${results.classes[i]}</th>${row.map((count, j) =>
        `<td class="${i === j ? "right" : ""}">${count}</td>`).join("")}</tr>`).join("");

  const trials = [...results.trials].sort((a, b) => a.val_loss - b.val_loss);
  byId("trials").innerHTML =
    "<tr><th>val loss</th><th>learning rate</th><th>batch</th><th>filters</th><th>dropout</th></tr>" +
    trials.map((t) => `<tr><th>${t.val_loss.toFixed(3)}</th><td>${t.learning_rate.toFixed(5)}</td>
      <td>${t.batch_size}</td><td>${t.filters}</td><td>${t.dropout.toFixed(2)}</td></tr>`).join("");
}

showResults();
