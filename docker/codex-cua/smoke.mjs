import assert from "node:assert/strict";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import { ActionStream, parseActions } from "./action-parser.mjs";

for (const code of ["process.exit()", "await app.click([1001,0]);", "await app.constructor();", "while(true){}", "await app.typeText(process.env.HOME);", "await app.click([2,3]);fetch(\"https://example.com\")"]) {
  assert.throws(() => parseActions(code));
}
assert.equal(parseActions("await app.click([0,1000]);void 0;").length, 1);
assert.equal(parseActions("await app.click([3,4],{clickCount:2,key:\"shift\",durationMs:500});").length, 1);
const stream = new ActionStream();
assert.equal(stream.push("await app.typeText(\"a;").length, 0);
assert.equal(stream.push("b\");await app.press").length, 1);
assert.equal(stream.push("Key(\"enter\");", true).length, 1);
const client = new Client({ name: "cua-smoke", version: "0.1.0" });
await client.connect(new StdioClientTransport({ command: "node", args: ["/opt/codex-cua/cua-mcp.mjs"], env: { DISPLAY: process.env.DISPLAY, PATH: process.env.PATH, HOME: process.env.HOME }, stderr: "inherit" }));
const tools = await client.listTools();
assert.deepEqual(tools.tools.map(t => t.name).sort(), ["js", "js_reset", "turn_ended"]);
async function call(code, expectError = false) {
  const result = await client.callTool({ name: "js", arguments: { code } });
  assert.equal(Boolean(result.isError), expectError);
  assert.ok(result.content.some(c => c.type === "image"));
  return result;
}
await call("await app.screenshot();");
await call("await app.click([1001,0]);", true);
const partial = await client.callTool({ name: "js", arguments: { code: "await app.typeText(\"streaming ", stream_id: "test", final: false } });
assert.equal(JSON.parse(partial.content[0].text).executed_actions, 0);
const completed = await client.callTool({ name: "js", arguments: { code: "cua verified\");", stream_id: "test", final: true } });
assert.equal(JSON.parse(completed.content[0].text).executed_actions, 1);
await call("await app.pressKey(\"Tab\");await app.pressKey(\"space\");await app.pressKey(\"Tab\");await app.pressKey(\"enter\");");
await call("await app.click([600,650]);await app.drag([600,650],[650,680]);await app.scroll([700,700],\"down\",2);");
await client.callTool({ name: "turn_ended", arguments: {} });
await client.close();
console.log("MCP smoke passed: literal parser, all five actions, images, persistent desktop, cleanup.");
