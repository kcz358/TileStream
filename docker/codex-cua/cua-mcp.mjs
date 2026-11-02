import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { appendFile, mkdir, readFile } from "node:fs/promises";
import { randomUUID } from "node:crypto";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { ActionStream, parseActions } from "./action-parser.mjs";

const runFile = promisify(execFile);
const root = process.env.CUA_ARTIFACT_DIR || "/artifacts";
const width = Number(process.env.CUA_WIDTH || 1440);
const height = Number(process.env.CUA_HEIGHT || 900);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
let lastObservation = null;
let queue = Promise.resolve();
let toolSequence = 0;
let pendingStream = null;
await mkdir(`${root}/observed`, { recursive: true });

function now() {
  return { utc: new Date().toISOString(), monotonic_ns: process.hrtime.bigint().toString() };
}

async function log(record) {
  await appendFile(`${root}/execution.jsonl`, JSON.stringify(record) + "\n");
}

function pixel([x, y]) {
  return [Math.min(width - 1, Math.round(x * width / 1000)), Math.min(height - 1, Math.round(y * height / 1000))];
}

function keyChord(value) {
  const aliases = { enter: "Return", return: "Return", escape: "Escape", esc: "Escape", backspace: "BackSpace", tab: "Tab", delete: "Delete", insert: "Insert", home: "Home", end: "End", pageup: "Prior", pagedown: "Next", left: "Left", right: "Right", up: "Up", down: "Down", super: "Super_L", ctrl: "ctrl", alt: "alt", shift: "shift", space: "space", capslock: "Caps_Lock", numlock: "Num_Lock", scrolllock: "Scroll_Lock", printscreen: "Print", pause: "Pause", menu: "Menu" };
  return value.split("+").map((part, index, all) => {
    const lower = part.toLowerCase();
    if (index < all.length - 1 && !["ctrl", "shift", "alt", "super"].includes(lower)) throw new Error("Invalid modifier");
    if (aliases[lower]) return aliases[lower];
    if (/^numpad[0-9]$/i.test(part)) return "KP_" + part.at(-1);
    if (/^f([1-9]|1[0-9]|2[0-4])$/i.test(part)) return part.toUpperCase();
    if (["plus", "minus", "equal", "comma", "period", "slash", "backslash", "semicolon", "apostrophe", "bracketleft", "bracketright", "grave"].includes(lower)) return lower;
    if (part.length === 1 && part.charCodeAt(0) >= 32 && part.charCodeAt(0) <= 126) return "U" + part.charCodeAt(0).toString(16).padStart(4, "0");
    throw new Error("Unsupported key name: " + part);
  }).join("+");
}

async function input(args) {
  await runFile("xdotool", args.map(String), { timeout: 10000, maxBuffer: 65536 });
}

async function release() {
  for (const button of [1, 2, 3]) await input(["mouseup", button]).catch(() => {});
  await input(["keyup", "ctrl", "shift", "alt", "Super_L"]).catch(() => {});
}

async function screenshot(callId) {
  const id = randomUUID();
  const path = `observed/${id}.png`;
  const started = now();
  await runFile("scrot", ["-p", `${root}/${path}`], { timeout: 10000 });
  const ended = now();
  const bytes = await readFile(`${root}/${path}`);
  lastObservation = { id, path, started, ended };
  await log({ type: "observation", call_id: callId, ...lastObservation, width, height });
  return { type: "image", data: bytes.toString("base64"), mimeType: "image/png" };
}

async function execute(action) {
  const { method, args } = action;
  if (method === "pressKey") return input(["key", "--clearmodifiers", keyChord(args[0])]);
  if (method === "typeText") return input(["type", "--clearmodifiers", "--delay", "5", "--", args[0]]);
  const [x, y] = pixel(args[0]);
  await input(["mousemove", x, y]);
  if (method === "scroll") {
    const button = { up: 4, down: 5, left: 6, right: 7 }[args[1]];
    return input(["click", "--repeat", args[2], "--delay", "60", button]);
  }
  if (method === "drag") {
    const [tx, ty] = pixel(args[1]);
    await input(["mousedown", 1]);
    try {
      for (let step = 1; step <= 12; step++) {
        await input(["mousemove", Math.round(x + (tx - x) * step / 12), Math.round(y + (ty - y) * step / 12)]);
        await sleep(20);
      }
    } finally {
      await input(["mouseup", 1]);
    }
    return;
  }
  const options = args[1] || {};
  const button = { left: 1, middle: 2, right: 3 }[options.mouseButton || "left"];
  const chord = options.key ? keyChord(options.key) : null;
  if (chord) await input(["keydown", chord]);
  try {
    for (let click = 0; click < (options.clickCount || 1); click++) {
      await input(["mousedown", button]);
      await sleep(options.durationMs || 40);
      await input(["mouseup", button]);
      if (click + 1 < (options.clickCount || 1)) await sleep(80);
    }
  } finally {
    await input(["mouseup", button]);
    if (chord) await input(["keyup", chord]);
  }
}

const instructions = `Screenshot-based Linux computer use. This is an independent action-code adapter, not the official Desktop runtime.
The app binding persists and targets the entire ${width}x${height} desktop. All coordinates are integer 0..1000 normalized to the full screen, NOT pixels or window coordinates.
First call: await app.screenshot();
Accepted JavaScript statements only:
await app.click([x,y], {mouseButton:"left",clickCount:1,key:"ctrl",durationMs:500});
await app.drag([x1,y1],[x2,y2]);
await app.scroll([x,y],"down",3);
await app.pressKey("ctrl+l"); await app.typeText("text"); void 0;
Click options are optional. Directions: up/down/left/right. Scroll amount is an integer number of wheel ticks, 1..30; this is not a calibrated conversion of CAD/PSAI source deltas.
Use at most 12 sequential calls with literal arguments. Variables, loops, imports, DOM access, networking and arbitrary JavaScript are rejected before execution. Do not use shell, web_search or another browser tool.
Each js call automatically returns the new full-desktop screenshot. Inspect it before choosing further actions. Empty code or void 0; observes without an action. Screenshot calls are observations, not training actions. Use only visible evidence. There is no getAXState or DOM API.`;

const server = new McpServer({ name: "aero-streaming-cua", version: "0.1.0" }, { instructions });
function serial(fn) {
  const result = queue.then(fn);
  queue = result.catch(() => {});
  return result;
}

server.registerTool("js", {
  description: instructions,
  inputSchema: { code: z.string().max(12000), timeout_ms: z.number().int().min(1000).max(60000).optional(), stream_id: z.string().min(1).max(80).optional(), final: z.boolean().optional() },
}, ({ code, timeout_ms = 30000, stream_id, final = true }) => serial(async () => {
  const callId = ++toolSequence;
  const started = now();
  let observationId = lastObservation?.id || null;
  const content = [];
  let count = 0;
  let error = null;
  await log({ type: "tool_start", call_id: callId, code, started, observation_id: observationId, stream_id, final });
  try {
    let actions;
    if (stream_id) {
      if (pendingStream && pendingStream.id !== stream_id) throw new Error("Finish or reset the pending stream first");
      pendingStream ||= { id: stream_id, parser: new ActionStream(), observationId };
      observationId = pendingStream.observationId;
      actions = pendingStream.parser.push(code, final);
      if (final) pendingStream = null;
    } else {
      if (pendingStream) throw new Error("Finish or reset the pending stream first");
      actions = parseActions(code);
    }
    if (!lastObservation && actions.some(a => a.method !== "screenshot")) throw new Error("Observe first with await app.screenshot();");
    for (const action of actions) {
      if (Date.now() - Date.parse(started.utc) > timeout_ms) throw new Error("Tool execution timeout");
      if (action.method === "screenshot") {
        content.push(await screenshot(callId));
        continue;
      }
      const record = { type: "action", call_id: callId, ...action, observation_id: observationId, started: now(), coordinate_space: "screen_0_1000", scroll_unit: "wheel_tick" };
      try {
        await execute(action);
        record.ok = true;
        count++;
      } catch (exc) {
        record.ok = false;
        record.error = exc.message;
        throw exc;
      } finally {
        record.ended = now();
        await log(record);
      }
    }
    await sleep(350);
    if (!actions.length || actions.at(-1).method !== "screenshot") content.push(await screenshot(callId));
  } catch (exc) {
    error = exc.message;
    pendingStream = null;
    await release();
    try { content.push(await screenshot(callId)); } catch { /* Preserve the original execution error. */ }
  }
  const ended = now();
  await log({ type: "tool_end", call_id: callId, ended, action_count: count, error });
  content.unshift({ type: "text", text: JSON.stringify({ call_id: callId, executed_actions: count, observation_id: lastObservation?.id, pending_characters: pendingStream?.parser.buffer.length || 0, error }) });
  return { content, isError: error !== null };
}));

server.registerTool("js_reset", { description: "Release held input and reset observation binding; desktop state is unchanged.", inputSchema: {} }, () => serial(async () => {
  await release();
  lastObservation = null;
  pendingStream = null;
  return { content: [await screenshot(++toolSequence)] };
}));
server.registerTool("turn_ended", { description: "Release held mouse buttons and modifier keys.", inputSchema: {} }, () => serial(async () => {
  await release();
  pendingStream = null;
  return { content: [{ type: "text", text: "Input released." }] };
}));
await server.connect(new StdioServerTransport());
process.stdin.on("end", async () => { await queue; await release(); await server.close(); });
