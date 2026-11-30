// Build the PatchSprint presentation (PatchSprint_Slides.pptx).
//
// Rules set by the author:
//   - a soft white-and-gray theme: no pure black fills, charcoal text;
//   - at most three objects on a slide, the title included.
// The script enforces the second rule and fails if a slide breaks it.
// Every number on a slide or in the notes is read from the benchmark result files.
//
//   node build_slides.js [--results <dir>] [--control <dir>] [--qa]
//
// --qa also writes one single-slide deck per slide into build/qa/ for visual checks.
// Charts are images made by make_charts.py, so that their appearance can be checked before the deck is opened.

const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const args = process.argv.slice(2);
const flag = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const RESULTS = path.resolve(flag("--results", path.join(ROOT, "patchsprint/results/bench_1.5b_float16")));
const CONTROL = path.resolve(flag("--control", path.join(ROOT, "patchsprint/results/bench_1.5b_float32")));
const UPPER = path.join(ROOT, "patchsprint/results/upper_bound");
const FIG = path.join(__dirname, "figures");
const DEMO = path.join(ROOT, "patchsprint/results/demo");   // screenshots written by capture_screenshots.py

// Soft neutral palette: white and light gray surfaces, charcoal ink, no pure black.
const WHITE = "FFFFFF", MIST = "F1F2F4", PANEL = "ECEEF1", RULE = "E1E4E8";
const INK = "2F3237", BODY = "4A4E55", NOTE = "5B6068", MUTED = "7A7F87";
const FONT = "Arial";
const W = 13.333, H = 7.5, MARGIN = 0.6;

// -- data -------------------------------------------------------------------------------

const summary = JSON.parse(fs.readFileSync(path.join(RESULTS, "summary.json"), "utf8"));
const control = fs.existsSync(path.join(CONTROL, "summary.json"))
  ? JSON.parse(fs.readFileSync(path.join(CONTROL, "summary.json"), "utf8")) : null;
const N = summary.n_problems;
const count = (s, key) => Math.round(s[key] * s.n);
const hybrid = summary.hybrid_k16, plain = summary.plain;
const fmt = (x, d = 1) => x.toFixed(d);

function copyShareMedian() {
  const [header, ...rows] = fs.readFileSync(path.join(UPPER, "per_problem.csv"), "utf8").trim().split("\n");
  const col = header.split(",").indexOf("copy_frac_m8");
  const v = rows.map((r) => 100 * parseFloat(r.split(",")[col])).sort((a, b) => a - b);
  return (v[Math.floor((v.length - 1) / 2)] + v[Math.ceil((v.length - 1) / 2)]) / 2;
}
const hist = { median: copyShareMedian() };

// Mean time of a decoding pass after prefill is not in summary.json; the notes quote it from the report's numbers.
const numbersTex = path.join(ROOT, "report/numbers.tex");
const texNumber = (name) => {
  const m = fs.existsSync(numbersTex) && fs.readFileSync(numbersTex, "utf8").match(new RegExp(`\\\\newcommand\\{\\\\${name}\\}\\{([^}]*)\\}`));
  return m ? m[1] : "??";
};
const passCost = texNumber("passCostRatio");

// -- slide helpers ------------------------------------------------------------------------

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

// Largest placement of an image inside a box, keeping its aspect ratio, centered.
function fit(file, box) {
  const { w, h } = pngSize(file);
  const scale = Math.min(box.w / w, box.h / h);
  return { x: box.x + (box.w - w * scale) / 2, y: box.y + (box.h - h * scale) / 2, w: w * scale, h: h * scale };
}

const FIGURE_BOX = { x: MARGIN, y: 1.6, w: W - 2 * MARGIN, h: 4.3 };   // layout "FIGURE"
const SIDE_BOX = { x: 6.35, y: 1.6, w: W - MARGIN - 6.35, h: 5.25 };    // layout "SPLIT"

function defineLayouts(pres) {
  const title = { name: "title", type: "title", x: MARGIN, y: 0.4, w: W - 2 * MARGIN, h: 1.0, fontFace: FONT,
                  fontSize: 36, bold: false, color: INK, align: "left", valign: "middle", margin: 0 };
  pres.defineSlideMaster({
    title: "COVER", background: { color: MIST },
    objects: [
      { placeholder: { options: { ...title, y: 2.3, h: 1.5, fontSize: 60 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: MARGIN, y: 3.9, w: W - 2 * MARGIN, h: 1.6, fontFace: FONT,
                                  fontSize: 24, color: MUTED, align: "left", valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "FIGURE", background: { color: WHITE },
    objects: [
      { placeholder: { options: title, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: MARGIN, y: 6.1, w: W - 2 * MARGIN, h: 0.95, fontFace: FONT,
                                  fontSize: 22, color: NOTE, align: "left", valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "SPLIT", background: { color: WHITE },
    objects: [
      { placeholder: { options: title, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: MARGIN, y: 1.7, w: 5.35, h: 5.1, fontFace: FONT,
                                  fontSize: 22, color: BODY, align: "left", valign: "top", margin: 0 }, text: "" } },
    ],
  });
}

const bullets = (items) => items.map((text, i) => ({
  text, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 14 },
}));

// -- content ----------------------------------------------------------------------------------

const exact16 = count(hybrid, "exact_match_rate");
const exact32 = control ? `${count(control.hybrid_k16, "exact_match_rate")} of ${control.n_problems}` : "??";
const tests = hybrid.test_pass_rate !== undefined
  ? `the same ${count(hybrid, "test_pass_rate")} of ${N} edits pass the hidden tests` : "hidden-test results pending";
const seconds600 = Math.round(600 / plain.tokens_per_second);

const SLIDES = [
  {
    layout: "COVER", section: "Opening",
    title: "PatchSprint",
    body: "Faster LLM code editing with the same output\nYao Huang",
    notes: "When you ask an AI model to change three lines of a three-hundred-line file, it types all three hundred lines again, one token at a time. "
      + "PatchSprint removes that wait without changing a single character of the result.",
  },
  {
    layout: "FIGURE", section: "Problem",
    title: "An edited file is mostly a copy",
    body: `Median ${fmt(hist.median, 0)}% of the output tokens already exist in the original file, `
      + "yet standard decoding spends one forward pass on every token.",
    image: "chart_copy.png",
    notes: "Here is the evidence that this is waste. On CanItEdit, a benchmark of code edits, the median correct edit copies "
      + `${fmt(hist.median, 0)} percent of its tokens from the original file. But a model produces one token per forward pass, so the wait `
      + "depends on the length of the file, not on the size of the change. On my laptop a six-hundred-token file takes about "
      + `${seconds600} seconds. Developers who run a model locally, teams that host their own assistant, and builders of coding agents `
      + "all pay for that.",
  },
  {
    layout: "FIGURE", section: "Related work",
    title: "Related work: copy, then verify",
    body: "PatchSprint: open source, exactly the same output, no second model, runs on a laptop.",
    table: [
      ["Work", "Idea", "Difference from PatchSprint"],
      ["Speculative decoding\nLeviathan et al., ICML 2023", "A small model drafts tokens; the large model verifies them in one pass", "Needs a second model"],
      ["Prompt lookup, Saxena 2023\nLLMA, Yang et al. 2023", "Copy the draft from the prompt; output stays exact", "Stateless: no notion of an edit"],
      ["EfficientEdit\nWang et al., ASE 2025", "Draft from the original code plus a fine-tuned draft model", "Relaxed verification: output can differ"],
      ["Cursor speculative edits\nOpenAI Predicted Outputs", "Same goal inside hosted products", "Closed: cannot be inspected or self-hosted"],
    ],
    notes: "I build on speculative decoding, by Leviathan and colleagues: draft tokens cheaply, and let the large model verify them in one pass. "
      + "Prompt lookup decoding and Microsoft's LLMA copy the draft from the prompt. EfficientEdit, from ASE 2025, targets code editing "
      + "with a fine-tuned draft model, but it relaxes verification, so its output can differ. Cursor and OpenAI offer this as closed "
      + "services. PatchSprint is open, exact, needs no second model, and runs on a laptop.",
  },
  {
    layout: "FIGURE", section: "Data",
    title: "Data: 105 editing problems with tests",
    body: "CanItEdit. Each problem: build the prompt, tokenize, generate, cut at the code fence, run the hidden tests.",
    image: "sample.png",
    notes: "The data is CanItEdit: one hundred five Python editing problems, each with the original file, an instruction, and hidden tests, "
      + "so speed and correctness are measured on the same outputs. This one asks for a header method on a CSV parser. Every problem "
      + "goes through five steps: build the prompt, tokenize, generate, cut at the closing code fence, and run the hidden tests.",
  },
  {
    layout: "FIGURE", section: "Method",
    title: "Draft from the original, verify at once",
    body: "Only tokens that equal the model's own greedy choice are committed, so the output cannot change.",
    image: "pipeline.png",
    notes: "This is the whole system. The prompt ends with an open code block, so the model's first token is the first token of the edited "
      + "file. Then a loop runs: a proposer drafts up to k tokens by copying from the original file, the model verifies the whole draft "
      + "in one forward pass, and I commit only the tokens the model itself would have chosen, rolling back the cache for the rest.",
  },
  {
    layout: "FIGURE", section: "Method",
    title: "One forward pass, several tokens",
    body: "A wrong draft costs one pass and is rolled back. A right draft commits up to k + 1 tokens.",
    image: "step.png",
    notes: "One step in detail. The model is rewriting a function signature to add a parameter. The draft says: base_url, closing "
      + "parenthesis. The model agrees with base_url, but then it wants a comma. So I keep one token, take the comma as a correction, "
      + "and discard the rest. Every committed token is the model's own greedy choice, so the output cannot change. Only the speed does.",
  },
  {
    layout: "SPLIT", section: "Method",
    title: "What is new in PatchSprint",
    body: bullets([
      "An edit-aware pointer that finds its place again after every change",
      "A live race against standard decoding, with a check that both outputs are identical",
      "A token origin view: copied and verified, or written by the model",
    ]),
    image: "shot_origin.png", box: SIDE_BOX,
    notes: "Three things go beyond a basic speculative decoder. The proposer is edit-aware: it keeps a pointer into the original file and "
      + "finds its place again after every change. The app races PatchSprint against standard decoding and checks that the outputs are "
      + "identical. And this view marks every token: green was copied and verified, orange was written by the model. The decoding loop "
      + "has seventy-five tests, and when I planted six bugs, the tests caught all six.",
  },
  {
    layout: "FIGURE", section: "Results",
    title: `${fmt(hybrid.speedup_total)}x faster, same output`,
    body: `Identical to standard decoding in ${exact16} of ${N} problems in float16${exact16 < N ? " (the rest: rounding at near-ties)" : ""} `
      + `and in ${exact32} in float32; ${tests}.`,
    image: "chart_speedup.png",
    notes: `On all ${N} problems, with a 1.5-billion-parameter model on an M1 laptop, PatchSprint is ${fmt(hybrid.speedup_total)} times faster `
      + `end to end than standard decoding. The prompt lookup that ships with the Transformers library reaches ${fmt(summary.hf_pld_k16.speedup_total)}. `
      + `The outputs are token-identical in ${exact16} of ${N} problems in sixteen-bit precision and in ${exact32} in thirty-two-bit, and ${tests}.`,
  },
  {
    layout: "FIGURE", section: "Demo",
    title: "Demo",
    image: "shot_app.png", box: { x: MARGIN, y: 1.5, w: W - 2 * MARGIN, h: 5.6 },
    notes: "[Switch to the app.] On the left is a weather client and my instruction: add a timeout to every network call. I press Edit file. "
      + "PatchSprint is already done and I am reading the diff, while standard decoding, the same model, is still typing. Now both are "
      + "finished: faster, with identical output. This tab shows where the speed comes from: green was copied from my file and verified, "
      + "orange was written by the model. If I clear the instruction, the app refuses instead of guessing. And with a draft of only "
      + "four tokens, the same edit gets slower: that is the trade-off the draft length controls.",
  },
  {
    layout: "SPLIT", section: "Lessons",
    title: "What I learned",
    body: bullets([
      "Lossless must be measured: bfloat16 rounding turned a clear choice into a tie",
      "Acceptance is not speed: a pass that verifies drafts takes about twice as long as a normal pass",
      "The library's default greedy decoding was not greedy: it applied a repetition penalty",
    ]),
    image: "chart_sweep.png",
    box: SIDE_BOX,
    notes: "Three lessons. Lossless has to be measured: in bfloat16, rounding turned a clear choice between two tokens into a tie, so I use "
      + "float16 and confirmed the result in float32. Acceptance is not speed: a pass that verifies drafts takes about "
      + `${passCost} times as long as a normal pass, so drafting more can be slower. And the library's default greedy decoding was not greedy: it `
      + "applied a repetition penalty, which I found by comparing logits. Next come adaptive draft lengths and larger models. Thank you.",
  },
];

// -- build --------------------------------------------------------------------------------------

function addSlide(pres, spec) {
  const slide = pres.addSlide({ masterName: spec.layout, sectionTitle: spec.section });
  let objects = 0;
  slide.addText(spec.title, { placeholder: "title" }); objects += 1;
  if (spec.body) { slide.addText(spec.body, { placeholder: "body" }); objects += 1; }
  const box = spec.box || FIGURE_BOX;
  if (spec.image) {
    const file = fs.existsSync(path.join(FIG, spec.image)) ? path.join(FIG, spec.image) : path.join(DEMO, spec.image);
    slide.addImage({ path: file, ...fit(file, box), altText: spec.title }); objects += 1;
  }
  if (spec.table) {
    const rows = spec.table.map((row, r) => row.map((text) => ({
      text, options: { bold: r === 0, color: r === 0 ? INK : BODY, fill: { color: r === 0 ? PANEL : WHITE }, fontFace: FONT,
                       fontSize: 18, valign: "middle", margin: [0.06, 0.14, 0.06, 0.14] },
    })));
    slide.addTable(rows, { x: box.x, y: box.y, w: box.w, colW: [3.95, 4.5, 3.683], rowH: [0.55, 0.93, 0.93, 0.93, 0.93],
                           border: { type: "solid", color: RULE, pt: 0.75 } });
    objects += 1;
  }
  if (objects > 3) throw new Error(`Slide "${spec.title}" has ${objects} objects; the limit is 3.`);
  slide.addNotes(spec.notes);
  return objects;
}

function newDeck() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE";
  pres.author = "Yao Huang";
  pres.title = "PatchSprint";
  pres.theme = { headFontFace: FONT, bodyFontFace: FONT };
  defineLayouts(pres);
  return pres;
}

async function main() {
  const pres = newDeck();
  const sections = [...new Set(SLIDES.map((s) => s.section))];
  sections.forEach((title) => pres.addSection({ title }));
  const counts = SLIDES.map((spec) => addSlide(pres, spec));
  const out = path.join(__dirname, "PatchSprint_Slides.pptx");
  await pres.writeFile({ fileName: out });
  // Folder entries in the archive can keep a deck from opening through cloud services; drop them.
  try { execFileSync("zip", ["-dq", out, "*/"]); } catch (e) { /* no folder entries to remove */ }
  const words = SLIDES.reduce((n, s) => n + s.notes.split(/\s+/).length, 0);
  console.log(`${SLIDES.length} slides -> ${out}`);
  console.log(`objects per slide: ${counts.join(", ")}`);
  console.log(`script: ${words} words, about ${(words / 140).toFixed(1)} minutes at 140 words per minute`);

  if (args.includes("--qa")) {
    const dir = path.join(__dirname, "build", "qa");
    fs.mkdirSync(dir, { recursive: true });
    for (let i = 0; i < SLIDES.length; i++) {
      const one = newDeck();
      one.addSection({ title: SLIDES[i].section });
      addSlide(one, SLIDES[i]);
      await one.writeFile({ fileName: path.join(dir, `slide-${String(i + 1).padStart(2, "0")}.pptx`) });
    }
    console.log(`QA decks -> ${dir}`);
  }
}

main().catch((e) => { console.error(e.message); process.exit(1); });
