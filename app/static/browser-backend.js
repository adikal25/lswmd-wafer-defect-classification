// In-browser stand-in for app/server.py, used by the static build
// (scripts/build_static_site.py). Models run with ONNX Runtime Web; each ONNX
// graph returns logits and a HiResCAM heatmap per class (wafermap/explain.py).
// Responses mirror the FastAPI endpoints so index.html works with either backend.
(() => {
  const ORT_VERSION = "1.31.1";
  const ORT_DIST = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  const MAX_SIDE = 512;

  let manifestPromise = null;
  let ortPromise = null;
  const sessions = new Map();

  function manifest() {
    manifestPromise ??= fetch("manifest.json").then((r) => {
      if (!r.ok) throw new Error(`Could not load manifest.json (${r.status})`);
      return r.json();
    });
    return manifestPromise;
  }

  function loadOrt() {
    ortPromise ??= new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = `${ORT_DIST}ort.wasm.min.js`;
      script.onload = () => { window.ort.env.wasm.wasmPaths = ORT_DIST; resolve(window.ort); };
      script.onerror = () => reject(new Error("Could not load ONNX Runtime Web."));
      document.head.append(script);
    });
    return ortPromise;
  }

  async function modelInfo(modelId) {
    const info = (await manifest()).models.find((m) => m.id === modelId);
    if (!info) throw new Error(`Unknown model ${modelId}.`);
    return info;
  }

  async function session(info) {
    if (!sessions.has(info.id)) {
      const ort = await loadOrt();
      sessions.set(info.id, ort.InferenceSession.create(info.onnx, { executionProviders: ["wasm"] }));
    }
    try {
      return await sessions.get(info.id);
    } catch (error) {
      sessions.delete(info.id);
      throw error;
    }
  }

  function softmax(logits, temperature = 1) {
    const scaled = logits.map((x) => x / temperature);
    const peak = Math.max(...scaled);
    const exps = scaled.map((x) => Math.exp(x - peak));
    const total = exps.reduce((a, b) => a + b, 0);
    return exps.map((x) => x / total);
  }

  const round = (x, digits) => Number(x.toFixed(digits));

  async function predictGrid(modelId, grid, camClass, extra) {
    const m = await manifest();
    const info = await modelInfo(modelId);
    if (camClass != null && !m.classes.includes(camClass)) {
      throw new Error(`cam_class must be one of ${m.classes.join(", ")}.`);
    }
    const ort = await loadOrt();
    const size = m.size;
    const input = new ort.Tensor("float32", Float32Array.from(grid.flat()), [1, size, size]);
    const outputs = await (await session(info)).run({ grid: input });
    const logits = Array.from(outputs.logits.data);
    const calibrated = softmax(logits, info.temperature);
    const predicted = calibrated.indexOf(Math.max(...calibrated));
    const explained = camClass ? m.classes.indexOf(camClass) : predicted;
    const plane = outputs.cams.data.subarray(explained * size * size, (explained + 1) * size * size);
    const cam = Array.from({ length: size }, (_, y) =>
      Array.from(plane.subarray(y * size, (y + 1) * size), (v) => round(v, 3)));
    const confidence = calibrated[predicted];
    return {
      model_id: modelId,
      classes: m.classes,
      grid,
      probabilities: calibrated.map((p) => round(p, 5)),
      raw_probabilities: softmax(logits).map((p) => round(p, 5)),
      predicted: m.classes[predicted],
      confidence,
      threshold: info.triage_threshold,
      decision: confidence >= info.triage_threshold ? "auto-label" : "review",
      cam_class: m.classes[explained],
      cam,
      ...extra,
    };
  }

  /* ---------- upload parsing, mirroring parse_upload / validate_wafer ---------- */
  function validateWafer(rows) {
    const height = rows.length, width = height ? rows[0].length : 0;
    if (!height || rows.some((r) => !Array.isArray(r) || r.length !== width)) {
      throw new Error("A wafer map must be a 2D grid with at least 2 rows and columns.");
    }
    if (Math.min(height, width) < 2) throw new Error("A wafer map must be a 2D grid with at least 2 rows and columns.");
    if (Math.max(height, width) > MAX_SIDE) throw new Error(`Wafer maps are limited to ${MAX_SIDE} dies per side.`);
    for (const row of rows) for (const v of row) {
      if (typeof v !== "number" || !Number.isFinite(v)) throw new Error("Wafer values must be numeric.");
      if (!Number.isInteger(v)) throw new Error("Wafer values must be whole numbers.");
      if (v !== 0 && v !== 1 && v !== 2) throw new Error("Wafer values must be 0 (no die), 1 (pass), or 2 (fail).");
    }
    return rows;
  }

  const NPY_TYPES = {
    b1: [Uint8Array, 1], i1: [Int8Array, 1], u1: [Uint8Array, 1], i2: [Int16Array, 2], u2: [Uint16Array, 2],
    i4: [Int32Array, 4], u4: [Uint32Array, 4], i8: [BigInt64Array, 8], u8: [BigUint64Array, 8],
    f4: [Float32Array, 4], f8: [Float64Array, 8],
  };

  function parseNpy(buffer) {
    const bytes = new Uint8Array(buffer);
    const magic = [0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59];
    if (!magic.every((b, i) => bytes[i] === b)) throw new Error("Not a .npy file.");
    const view = new DataView(buffer);
    const major = bytes[6];
    const headerLength = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
    const headerStart = major === 1 ? 10 : 12;
    const header = new TextDecoder("latin1").decode(bytes.subarray(headerStart, headerStart + headerLength));
    const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
    const fortran = /'fortran_order':\s*True/.test(header);
    const shape = (/'shape':\s*\(([^)]*)\)/.exec(header)?.[1] ?? "")
      .split(",").map((s) => s.trim()).filter(Boolean).map(Number);
    if (!descr || descr.startsWith(">") || !NPY_TYPES[descr.slice(1)]) {
      throw new Error(`Unsupported .npy dtype ${descr ?? "?"}; use integer or float values.`);
    }
    if (shape.length !== 2) throw new Error("A wafer map must be a 2D grid with at least 2 rows and columns.");
    const [ArrayType, width] = NPY_TYPES[descr.slice(1)];
    const offset = headerStart + headerLength;
    const count = shape[0] * shape[1];
    if (buffer.byteLength < offset + count * width) throw new Error("The .npy file is truncated.");
    const data = new ArrayType(buffer.slice(offset, offset + count * width));
    const [height, cols] = shape;
    return Array.from({ length: height }, (_, y) => Array.from({ length: cols }, (_, x) =>
      Number(data[fortran ? x * height + y : y * cols + x])));
  }

  function parseText(text) {
    const trimmed = text.trim();
    const split = trimmed.includes(",") ? (line) => line.split(",") : (line) => line.trim().split(/\s+/);
    return trimmed.split(/\r?\n/).filter((line) => line.trim() && !line.trim().startsWith("#"))
      .map((line) => split(line).map((cell) => {
        const value = Number(cell.trim());
        if (cell.trim() === "" || Number.isNaN(value)) throw new Error(`Could not read value "${cell.trim()}".`);
        return value;
      }));
  }

  async function parseUpload(file) {
    const name = file.name || "upload.csv";
    const suffix = name.includes(".") ? name.slice(name.lastIndexOf(".")).toLowerCase() : "";
    let rows;
    try {
      if (suffix === ".npy") rows = parseNpy(await file.arrayBuffer());
      else if (suffix === ".json") rows = JSON.parse(await file.text());
      else rows = parseText(await file.text());
    } catch (error) {
      throw new Error(`Could not read ${name}: ${error.message}`);
    }
    if (!Array.isArray(rows)) throw new Error("A wafer map must be a 2D grid with at least 2 rows and columns.");
    if (rows.length && !Array.isArray(rows[0])) rows = [rows];
    return validateWafer(rows);
  }

  // Pad to a square with background, then nearest-neighbor resize (wafermap.data.preprocess).
  function preprocess(rows, size) {
    const height = rows.length, width = rows[0].length, side = Math.max(height, width);
    const y0 = Math.floor((side - height) / 2), x0 = Math.floor((side - width) / 2);
    const at = (y, x) => {
      const r = y - y0, c = x - x0;
      return r >= 0 && r < height && c >= 0 && c < width ? rows[r][c] : 0;
    };
    const index = Array.from({ length: size }, (_, i) => Math.round((i * (side - 1)) / (size - 1)));
    return index.map((y) => index.map((x) => at(y, x)));
  }

  window.waferBrowserBackend = {
    async models() {
      return (await manifest()).models;
    },
    async samples(modelId) {
      const m = await manifest();
      const rows = m.gallery[modelId];
      if (!rows) throw new Error(`Unknown model ${modelId}.`);
      return m.samples.map((s, i) => ({ ...s, ...rows[i] }));
    },
    async predictSample(modelId, sampleId, camClass) {
      const sample = (await manifest()).samples.find((s) => s.id === sampleId);
      if (!sample) throw new Error(`Unknown test sample ${sampleId}.`);
      return predictGrid(modelId, sample.grid, camClass, {
        sample_id: sampleId, true_label: sample.label, original_shape: [sample.grid.length, sample.grid[0].length],
      });
    },
    async predictUpload(modelId, file, camClass) {
      const rows = await parseUpload(file);
      const grid = preprocess(rows, (await manifest()).size);
      return predictGrid(modelId, grid, camClass, {
        sample_id: null, true_label: null, original_shape: [rows.length, rows[0].length],
      });
    },
  };
})();
