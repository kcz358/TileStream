import { parse, tokenizer } from "acorn";

const methods = new Set(["click", "drag", "scroll", "pressKey", "typeText", "screenshot", "mouseDown", "mouseMove", "mouseUp", "keyDown", "keyUp"]);

function literal(node) {
  if (node.type === "Literal" && !node.regex && !node.bigint) return node.value;
  if (node.type === "ArrayExpression") return node.elements.map(literal);
  if (node.type === "ObjectExpression") {
    const result = Object.create(null);
    for (const prop of node.properties) {
      if (prop.type !== "Property" || prop.kind !== "init" || prop.method || prop.computed || prop.shorthand) {
        throw new Error("Only literal options are allowed");
      }
      const key = prop.key.type === "Identifier" ? prop.key.name : prop.key.value;
      if (["__proto__", "constructor", "prototype"].includes(key)) throw new Error("Invalid option");
      result[key] = literal(prop.value);
    }
    return result;
  }
  throw new Error("Arguments must be JSON literals");
}

function point(value) {
  if (!Array.isArray(value) || value.length !== 2 || value.some(v => !Number.isInteger(v) || v < 0 || v > 1000)) {
    throw new Error("Coordinates must be two integers from 0 to 1000");
  }
}

function text(value, max = 2000) {
  if (typeof value !== "string" || !value.length || value.length > max || value.includes("\0")) {
    throw new Error("Invalid text argument");
  }
}

function validate(method, args) {
  const counts = { click: [1, 2], drag: [2, 3], scroll: [3, 4], pressKey: [1, 2], typeText: [1], screenshot: [0], mouseDown: [1, 2], mouseMove: [1], mouseUp: [1, 2], keyDown: [1], keyUp: [1] };
  if (!counts[method].includes(args.length)) throw new Error("Wrong argument count for " + method);
  if (["click", "drag", "scroll", "mouseDown", "mouseMove", "mouseUp"].includes(method)) point(args[0]);
  if (method === "drag") point(args[1]);
  const optionIndex = { click: 1, drag: 2, scroll: 3, pressKey: 1, mouseDown: 1, mouseUp: 1 }[method];
  if (optionIndex !== undefined && args[optionIndex] !== undefined) {
    const options = args[optionIndex];
    if (!options || typeof options !== "object" || Array.isArray(options)) throw new Error("Invalid click options");
    for (const key of Object.keys(options)) {
      if (!["mouseButton", "clickCount", "key", "durationMs", "modifiers", "path", "repeat"].includes(key)) throw new Error("Unknown action option: " + key);
    }
    if (options.mouseButton !== undefined && !["left", "middle", "right", "back", "forward"].includes(options.mouseButton)) throw new Error("Unsupported mouse button");
    if (options.clickCount !== undefined && (!Number.isInteger(options.clickCount) || options.clickCount < 1)) throw new Error("clickCount must be positive");
    if (options.repeat !== undefined && (method !== "pressKey" || !Number.isInteger(options.repeat) || options.repeat < 1)) throw new Error("repeat requires a positive key repeat count");
    if (options.durationMs !== undefined && (!Number.isInteger(options.durationMs) || options.durationMs < 0)) throw new Error("durationMs must be non-negative");
    if (options.modifiers !== undefined && (!Number.isInteger(options.modifiers) || options.modifiers < 0 || options.modifiers > 15)) throw new Error("Unsupported native modifier mask");
    if (options.path !== undefined) {
      if (method !== "drag" || !Array.isArray(options.path)) throw new Error("path requires a drag waypoint array");
      options.path.forEach(point);
    }
    if (options.key !== undefined) text(options.key, 100);
  }
  if (method === "scroll") {
    if (!["up", "down", "left", "right"].includes(args[1])) throw new Error("Invalid scroll direction");
    if (typeof args[2] !== "number" || !Number.isFinite(args[2]) || args[2] <= 0) throw new Error("Scroll amount must be positive");
  }
  if (["pressKey", "keyDown", "keyUp"].includes(method)) text(args[0], 100);
  if (method === "typeText") text(args[0]);
}

export function parseActions(code) {
  if (typeof code !== "string" || code.length > 12000) throw new Error("Code exceeds 12000 characters");
  const tree = parse(code, { ecmaVersion: "latest", sourceType: "module", allowAwaitOutsideFunction: true });
  const actions = [];
  for (const statement of tree.body) {
    const expr = statement.expression;
    if (statement.type === "EmptyStatement") continue;
    if (statement.type !== "ExpressionStatement") throw new Error("Only await app.method(...) and void 0; are allowed");
    if (expr.type === "UnaryExpression" && expr.operator === "void" && expr.argument.type === "Literal" && expr.argument.value === 0) continue;
    const call = expr.type === "AwaitExpression" ? expr.argument : null;
    const member = call?.callee;
    if (call?.type !== "CallExpression" || call.optional || member?.type !== "MemberExpression" || member.computed || member.optional || member.object.type !== "Identifier" || member.object.name !== "app") {
      throw new Error("Only direct await app.method(...) calls are allowed");
    }
    const method = member.property.name;
    if (!methods.has(method)) throw new Error("Unsupported app method: " + method);
    const args = call.arguments.map(literal);
    validate(method, args);
    actions.push({ method, args, code: `await app.${method}(${args.map(a => JSON.stringify(a)).join(",")});` });
  }
  if (actions.length > 12) throw new Error("At most 12 operations per tool call");
  return actions;
}

export class ActionStream {
  constructor() { this.buffer = ""; }

  push(chunk, final = false) {
    const source = this.buffer + chunk;
    if (source.length > 12000) throw new Error("Pending stream exceeds 12000 characters");
    if (final) {
      const actions = parseActions(source);
      this.buffer = "";
      return actions;
    }
    let end = 0;
    let depth = 0;
    try {
      for (const token of tokenizer(source, { ecmaVersion: "latest" })) {
        const label = token.type.label;
        if (["(", "[", "{"].includes(label)) depth++;
        if ([")", "]", "}"].includes(label)) depth--;
        if (label === ";" && depth === 0) end = token.end;
      }
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
    }
    const actions = parseActions(source.slice(0, end));
    this.buffer = source.slice(end);
    return actions;
  }
}
