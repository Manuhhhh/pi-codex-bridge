import { createHash } from "node:crypto";
import { getCurrentSystemPrompt, type ImageContent, type Message, type TextContent, type ToolResultMessage } from "@earendil-works/pi-ai";
import { PI_TOOL_NAMESPACE } from "./codex-policy.js";
import { PROVIDER_ID } from "./models.js";
import type { JsonObject } from "./protocol.js";

/**
 * Where a Pi assistant message left its Codex thread. The message's
 * `responseId` stores the thread, the turn that produced the message, and the
 * two things Codex fixes at thread start: the signature of Pi's tools and the
 * digest of Pi's system prompt. The message itself gives the model that wrote
 * it and the tool calls it made.
 */
export interface Boundary {
	index: number;
	threadId: string;
	turnId: string;
	toolSignature: string;
	promptDigest: string;
	model: string;
	/** The message's tool calls, in order: the batch Codex waits on. */
	toolCallIds: string[];
	stopReason: "stop" | "toolUse";
}

const RESPONSE_ID_PREFIX = "codex-thread";

export function encodeResponseId(threadId: string, turnId: string, toolSignature: string, promptDigest: string): string {
	return `${RESPONSE_ID_PREFIX}:${threadId}:${turnId}:${toolSignature}:${promptDigest}`;
}

/** The standalone bridge writes the versioned digest. Older package builds
 * wrote the plain digest for the same system prompt. */
export function systemPromptDigest(messages: readonly Message[], format: "standalone" | "legacy" = "standalone"): string {
	const hash = createHash("sha256");
	if (format === "standalone") hash.update("pi-edit-guidance-v1\0");
	return hash.update(getCurrentSystemPrompt(messages)).digest("hex").slice(0, 16);
}

/** The latest pi-codex assistant message that ended cleanly. An errored or
 * aborted message is not a boundary: Codex may hold part of that turn while
 * Pi's transcript holds another part. */
export function findBoundary(messages: readonly Message[]): Boundary | undefined {
	for (let index = messages.length - 1; index >= 0; index--) {
		const message = messages[index];
		if (message.role !== "assistant" || message.provider !== PROVIDER_ID) continue;
		if (message.stopReason !== "stop" && message.stopReason !== "toolUse") continue;
		const parts = message.responseId?.split(":");
		if (parts?.length !== 5 || parts[0] !== RESPONSE_ID_PREFIX || parts.some((part) => part.length === 0)) continue;
		return {
			index,
			threadId: parts[1],
			turnId: parts[2],
			toolSignature: parts[3],
			promptDigest: parts[4],
			model: message.model,
			toolCallIds: message.content.flatMap((item) => item.type === "toolCall" ? [item.id] : []),
			stopReason: message.stopReason,
		};
	}
	return undefined;
}

function textItem(text: string): JsonObject {
	return { type: "text", text, text_elements: [] };
}

function imageItem(image: ImageContent): JsonObject {
	return { type: "image", url: `data:${image.mimeType};base64,${image.data}` };
}

export function userInput(content: string | Array<TextContent | ImageContent>): JsonObject[] {
	if (typeof content === "string") return [textItem(content)];
	return content.map((item) => item.type === "text" ? textItem(item.text) : imageItem(item));
}

/**
 * What follows a boundary: the user input for Codex and the tool results.
 * `clean` is false when anything else follows: another model's turn, a
 * pi-codex message that errored or was aborted, or tool results after a
 * boundary that called no tool. Codex then does not hold what Pi holds.
 */
export function afterBoundary(messages: readonly Message[], boundary: Boundary): { input: JsonObject[]; toolResults: ToolResultMessage[]; clean: boolean } {
	const later = messages.slice(boundary.index + 1);
	return {
		input: later.flatMap((message) => message.role === "user" ? userInput(message.content) : []),
		toolResults: later.filter((message): message is ToolResultMessage => message.role === "toolResult"),
		clean: later.every((message) => message.role === "user" || (message.role === "toolResult" && boundary.stopReason === "toolUse")),
	};
}

/** The pre-injection turn payload, exposed only to existing payload hooks. */
export function legacyReplayInput(messages: readonly Message[], input: JsonObject[]): JsonObject[] {
	const history = messages.filter((message) => message.role !== "system");
	while (history.at(-1)?.role === "user") history.pop();
	const replay: JsonObject[] = [];
	let entries = ["Conversation so far, replayed from Pi:"];
	for (const message of history) {
		if (message.role === "assistant") {
			const parts = message.content.flatMap((item) => {
				if (item.type === "text") return [item.text];
				if (item.type === "toolCall") return [`[called ${item.name} ${JSON.stringify(item.arguments)}]`];
				return [];
			});
			entries.push(`Assistant:\n${parts.join("\n")}`);
		} else if (message.role === "user" || message.role === "toolResult") {
			const header = message.role === "user" ? "User:" : `Tool result (${message.toolName}):`;
			const parts = userInput(message.content);
			entries.push(`${header}\n${parts.flatMap((part) => part.type === "text" ? [part.text] : []).join("\n")}`);
			const images = parts.filter((part) => part.type === "image");
			if (images.length > 0) {
				replay.push(textItem(entries.join("\n\n")), ...images);
				entries = [];
			}
		}
	}
	if (entries.length > 0 && history.length > 0) replay.push(textItem(entries.join("\n\n")));
	return [...replay, ...input];
}

function historyContent(content: string | readonly (TextContent | ImageContent)[]): JsonObject[] {
	if (typeof content === "string") return [{ type: "input_text", text: content }];
	return content.map((item): JsonObject => {
		if (item.type === "text") return { type: "input_text", text: item.text };
		return { type: "input_image", image_url: `data:${item.mimeType};base64,${item.data}` };
	});
}

/** `thread/inject_items` takes Responses API history. Only trailing user
 * messages start a new turn; historical results never answer live calls. */
export function replayInput(messages: readonly Message[], piNameByCodexName: ReadonlyMap<string, string>): { history: JsonObject[]; input: JsonObject[] } {
	const conversation = messages.filter((message) => message.role !== "system");
	let start = conversation.length;
	while (start > 0 && conversation[start - 1].role === "user") start--;
	const input = conversation.slice(start).flatMap((message) => message.role === "user" ? userInput(message.content) : []);
	const history: JsonObject[] = [];
	const nameByPiName = new Map(Array.from(piNameByCodexName, ([codex, pi]) => [pi, codex]));
	const pending = new Map<string, string>();
	for (const message of conversation.slice(0, start)) {
		if (message.role === "user") {
			history.push({ type: "message", role: "user", content: historyContent(message.content) });
		} else if (message.role === "assistant") {
			let content: JsonObject[] = [];
			const flush = () => {
				if (content.length > 0) history.push({ type: "message", role: "assistant", content });
				content = [];
			};
			for (const item of message.content) {
				if (item.type === "text") content.push({ type: "output_text", text: item.text });
				if (item.type !== "toolCall") continue;
				flush();
				pending.set(item.id, item.name);
				history.push({ type: "function_call", call_id: item.id, namespace: PI_TOOL_NAMESPACE, name: nameByPiName.get(item.name) ?? item.name, arguments: JSON.stringify(item.arguments) });
			}
			flush();
		} else if (message.role === "toolResult") {
			const parts = historyContent(message.content);
			const output = message.content.length === 1 && message.content[0].type === "text" ? message.content[0].text : parts;
			if (pending.get(message.toolCallId) === message.toolName) {
				pending.delete(message.toolCallId);
				history.push({ type: "function_call_output", call_id: message.toolCallId, output });
			} else {
				// A pruned transcript can retain a result without its call. Codex
				// removes orphan IDs, but keeps explicitly named standalone outputs.
				history.push({ type: "function_call_output", namespace: PI_TOOL_NAMESPACE, name: nameByPiName.get(message.toolName) ?? message.toolName, output });
			}
		}
	}
	return { history, input };
}
