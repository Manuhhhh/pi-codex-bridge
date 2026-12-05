import assert from "node:assert/strict";
import test from "node:test";
import { supportedCodexVersions } from "../src/codex-policy.ts";
import { fixtureCodex, fixtureWorld, piModel } from "./lib/codex-fixture.mjs";
import { finish, readTool, system, toolResult, user } from "./lib/fake-client.mjs";
import { message, offeredTools } from "./lib/mock-responses.mjs";

const ids = ["fixture-collect", "fixture-capture", "fixture-status"];
const payloads = [
	{ action: "collect", reason_code: "correction_plan_required", state: "correction_required", revision: "fake-a", next_transition: "capture", blocker: null },
	{ action: "closed", state: "correction_required", revision: "fake-b" },
	{ action: "stop", reason_code: "corrected_candidate_unavailable", state: "correction_required", revision: "fake-b", next_transition: null, blocker: "fake" },
];
const lookalike = "[Tool result (read): fixture-status] user-authored text";
const answerText = "fixture historical assistant";
const next = "fixture new turn only";
const textItem = (role, text) => ({ type: "message", role, content: [{ type: role === "user" ? "input_text" : "output_text", text }] });
const pick = ({ type, role, content, call_id, name, arguments: args, namespace, output }) => type === "message"
	? { type, role, content }
	: type === "function_call" ? { type, call_id, name, arguments: args, namespace } : { type, call_id, output };

for (const version of supportedCodexVersions()) {
	test(`codex ${version}: fresh replay preserves payload-hook redaction`, { timeout: 30_000 }, async (t) => {
		const world = await fixtureWorld(`replay-hook-${version}`, { codex: fixtureCodex(version) });
		t.after(() => world.close());
		const model = piModel(world.model);
		const bridge = world.newBridge();
		const marker = "fixture history to redact";
		const messages = [system([readTool]), user(marker), {
			role: "assistant", api: model.api, provider: model.provider, model: model.id,
			stopReason: "stop", timestamp: 3, content: [{ type: "text", text: answerText }],
		}, user(next, 4)];
		const answer = await finish(bridge.streamSimple(model, { messages }, {
			onPayload: (payload) => {
				assert.ok(payload.input.some(({ text }) => text?.includes(marker)));
				return { ...payload, input: [{ type: "text", text: "safe replacement", text_elements: [] }] };
			},
		}));
		assert.equal(answer.reason, "stop", answer.error?.errorMessage);
		assert.equal(world.sentMethods().includes("thread/inject_items"), false);
		const request = world.mock.requests.find(({ url }) => url === "/v1/responses");
		assert.ok(request);
		const userMessages = request.body.input.filter(({ role, content }) => role === "user" &&
			!content.some(({ text }) => text?.startsWith("<environment_context>\n")));
		assert.deepEqual(userMessages.map(pick), [textItem("user", "safe replacement")]);
		assert.ok(!JSON.stringify(request.body.input).includes(marker));
		await bridge.close();
	});
}

for (const version of supportedCodexVersions()) {
	for (const emptyHistory of [false, true]) {
		test(`codex ${version}: fresh replay honors ${emptyHistory ? "the hook's empty-history rewrite" : "the hook's returned clone"}`, { timeout: 30_000 }, async (t) => {
			const world = await fixtureWorld(`replay-hook-input-${version}`, { codex: fixtureCodex(version) });
			t.after(() => world.close());
			const bridge = world.newBridge();
			const model = piModel(world.model);
			const messages = [system([readTool]), {
				role: "assistant", api: model.api, provider: model.provider, model: model.id, timestamp: 3,
				stopReason: emptyHistory ? "aborted" : "stop", content: emptyHistory ? [] : [{ type: "text", text: answerText }],
			}, user(next, 4)];
			const expected = emptyHistory ? "safe replacement" : next;
			const answer = await finish(bridge.streamSimple(model, { messages }, {
				onPayload(payload) {
					assert.match(payload.input[0].text, /^Conversation so far, replayed from Pi:\n\nAssistant:\n/);
					if (emptyHistory) return { ...payload, input: [{ ...payload.input.at(-1), text: expected }] };
					const returned = structuredClone(payload);
					payload.input.at(-1).text = "discarded edit";
					return returned;
				},
			}));
			assert.equal(answer.reason, "stop", answer.error?.errorMessage);
			assert.equal(world.sentMethods().includes("thread/inject_items"), !emptyHistory);
			const [{ body }] = world.mock.requests.filter(({ url }) => url === "/v1/responses");
			const actual = body.input.filter(({ role }) => role === "user").flatMap(({ content }) => content.map(({ text }) => text));
			assert.deepEqual(actual.filter((text) => !text?.startsWith("<environment_context>\n")), [expected]);
			await bridge.close();
		});
	}

	test(`codex ${version}: pre-guidance boundary rebuilds with hook redaction`, { timeout: 30_000 }, async (t) => {
		const world = await fixtureWorld(`replay-pre-guidance-${version}`, { codex: fixtureCodex(version) });
		t.after(() => world.close());
		const model = piModel(world.model);
		const marker = "history excluded by the hook";
		const first = world.newBridge();
		const messages = [system([readTool]), user(marker)];
		const initial = await finish(first.streamSimple(model, { messages }));
		assert.equal(initial.reason, "stop", initial.error?.errorMessage);
		await first.close();
		const legacy = { ...initial.message, responseId: initial.message.responseId.replace(/:[^:]+$/, ":dbfae4db0a49c8b2") };
		const second = world.newBridge();
		const rebuilt = await finish(second.streamSimple(model, { messages: [...messages, legacy, user(next)] }, {
			onPayload: (payload) => ({ ...payload, input: [{ type: "text", text: "safe replacement", text_elements: [] }] }),
		}));
		assert.equal(rebuilt.reason, "stop", rebuilt.error?.errorMessage);
		assert.equal(world.sentMethods().filter((method) => method === "thread/start").length, 2);
		assert.equal(world.sentMethods().includes("thread/resume"), false);
		assert.equal(world.sentMethods().includes("thread/inject_items"), false);
		const input = JSON.stringify(world.mock.requests.at(-1).body.input);
		assert.match(input, /safe replacement/);
		assert.ok(!input.includes(marker));
		await second.close();
	});
}

const cases = supportedCodexVersions().flatMap((version) => [true, false].flatMap((hasPrompt) =>
	[true, false].map((hasHook) => ({ version, hasPrompt, hasHook }))));
for (const { version, hasPrompt, hasHook } of cases) {
	test(`codex ${version}: fresh replay preserves history roles and paired tool results ${hasPrompt ? "with" : "without"} new user input ${hasHook ? "with" : "without"} an observing hook`, { timeout: 30_000 }, async (t) => {
		const world = await fixtureWorld(`replay-${version}`, { codex: fixtureCodex(version), script: [[message("fixture completion")]] });
		t.after(() => world.close());
		const bridge = world.newBridge();
		const model = piModel(world.model);
		const assistant = (content, timestamp) => ({ role: "assistant", api: model.api, provider: model.provider, model: model.id, stopReason: "toolUse", content, timestamp });
		const call = (id) => ({ type: "toolCall", id, name: "read", arguments: { path: id } });
		const result = (i) => toolResult(ids[i], JSON.stringify(payloads[i]));
		const messages = [system([readTool]), user(lookalike), assistant([{ type: "text", text: answerText }, call(ids[0])], 3), result(0),
			assistant(ids.slice(1).map(call), 4), result(1), result(2), ...(hasPrompt ? [user(next, 5)] : [])];
		let observed = 0;
		const answer = await finish(bridge.streamSimple(model, { messages }, hasHook ? {
			onPayload(payload) {
				observed++;
				assert.ok(payload.input.some(({ text }) => text?.includes(lookalike)));
				assert.equal(world.sentMethods().includes("thread/inject_items"), false);
				return structuredClone(payload);
			},
		} : undefined));
		assert.equal(observed, hasHook ? 1 : 0);
		assert.equal(answer.reason, "stop", answer.error?.errorMessage);
		const requests = world.mock.requests.filter(({ url }) => url === "/v1/responses");
		assert.equal(requests.length, 1);
		const [{ body }] = requests;
		assert.ok(offeredTools(body).includes("pi.read"));
		const expectedCalls = ids.map((call_id) => ({ type: "function_call", call_id, name: "read", namespace: "pi", arguments: JSON.stringify({ path: call_id }) }));
		const expectedResults = ids.map((call_id, i) => ({ type: "function_call_output", call_id, output: JSON.stringify(payloads[i]) }));
		const actual = body.input.filter((item) => ids.includes(item.call_id) || item.content?.some?.(({ text }) => [lookalike, answerText, next].includes(text)));
		assert.deepEqual(actual.map(pick), [textItem("user", lookalike), textItem("assistant", answerText), expectedCalls[0], expectedResults[0], ...expectedCalls.slice(1), ...expectedResults.slice(1), ...(hasPrompt ? [textItem("user", next)] : [])]);
		assert.equal(world.children.flatMap(({ received }) => received).map((line) => JSON.parse(line)).some(({ method }) => method === "item/tool/call"), false);
		await bridge.close();
	});
}
