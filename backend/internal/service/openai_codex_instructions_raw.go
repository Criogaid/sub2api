package service

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

// decodeCodexJSONString decodes a JSON string with encoding/json semantics
// (preserving lone surrogate behavior via json.Unmarshal) while taking a
// zero-copy fast path for plain unescaped valid-UTF-8 strings.
func decodeCodexJSONString(value gjson.Result) (text string, isString bool, err error) {
	if value.Type != gjson.String {
		return "", false, nil
	}
	raw := value.Raw
	if len(raw) >= 2 && raw[0] == '"' && raw[len(raw)-1] == '"' {
		inner := raw[1 : len(raw)-1]
		plain := true
		for i := 0; i < len(inner); i++ {
			b := inner[i]
			if b < 0x20 || b == '\\' || b == '"' {
				plain = false
				break
			}
		}
		if plain && utf8.ValidString(inner) {
			return inner, true, nil
		}
	}
	if err := json.Unmarshal([]byte(raw), &text); err != nil {
		return "", false, err
	}
	return text, true, nil
}

// rewriteCodexSystemItemRaw rewrites a single role:"system" input element to
// role:"developer" on an item-sized buffer instead of mutating the whole body.
func rewriteCodexSystemItemRaw(item gjson.Result, index int) (string, error) {
	itemBytes := []byte(item.Raw)
	var content any
	text, isString, err := decodeCodexJSONString(item.Get("content"))
	if err != nil {
		return "", fmt.Errorf("decode codex system message input.%d.content: %w", index, err)
	}
	if isString {
		content = text
	}
	fields := codexSystemMessageDeveloperFields(item.Get("type").Exists(), content)
	for _, key := range []string{"role", "type", "content"} {
		value, ok := fields[key]
		if !ok {
			continue
		}
		raw, marshalErr := marshalOpenAIUpstreamJSON(value)
		if marshalErr != nil {
			return "", fmt.Errorf("marshal codex system message input.%d.%s: %w", index, key, marshalErr)
		}
		next, err := sjson.SetRawBytes(itemBytes, key, raw)
		if err != nil {
			return "", fmt.Errorf("rewrite codex system message input.%d.%s: %w", index, key, err)
		}
		itemBytes = next
	}
	parts := item.Get("content")
	if parts.IsArray() {
		var rewriteErr error
		parts.ForEach(func(key, part gjson.Result) bool {
			if !isCodexLegacyTextPart(part.Get("type").String(), part.Get("text").Type == gjson.String) {
				return true
			}
			path := fmt.Sprintf("content.%d.type", key.Int())
			next, err := sjson.SetBytes(itemBytes, path, "input_text")
			if err != nil {
				rewriteErr = fmt.Errorf("rewrite codex system message input.%d.%s: %w", index, path, err)
				return false
			}
			itemBytes = next
			return true
		})
		if rewriteErr != nil {
			return "", rewriteErr
		}
	}
	return string(itemBytes), nil
}

// 直接复用客户端字符串的 JSON 表示，让 HTTP 和 WS 重放保留相同的转义。
func codexRawUserMessage(input gjson.Result) string {
	if input.Type != gjson.String || strings.TrimSpace(input.String()) == "" {
		return ""
	}
	return `{"type":"message","role":"user","content":` + input.Raw + `}`
}

// WS 入口已确认启用图片桥接。重放后只检查最终模型与指令消息，保留原始工具和历史正文。
func appendCodexImageBridgeInstructionsRaw(body []byte) ([]byte, bool, error) {
	root := parseRawJSONView(body)
	if isCodexSparkModel(root.Get("model").String()) {
		return body, false, nil
	}
	input := root.Get("input")
	if !input.IsArray() || hasDuplicateJSONObjectKeys(root) {
		var decoded map[string]any
		if err := decodeOpenAIJSONUseNumber(body, &decoded); err != nil {
			return nil, false, err
		}
		if !applyCodexImageGenerationBridgeInstructions(decoded) {
			return body, false, nil
		}
		out, err := marshalOpenAIUpstreamJSON(decoded)
		return out, err == nil, err
	}
	if inst := root.Get("instructions"); inst.Type == gjson.String && strings.Contains(inst.String(), codexImageGenerationBridgeMarker) {
		return body, false, nil
	}
	var items []string
	at := 0
	var decodeErr error
	found := false
	input.ForEach(func(_, item gjson.Result) bool {
		role, kind := item.Get("role").String(), item.Get("type")
		if len(items) == at && (role == "developer" || kind.String() == "additional_tools") {
			at++
		}
		if (role == "developer" || role == "system") && (!kind.Exists() || kind.String() == "message") {
			var msg map[string]any
			decodeErr = decodeOpenAIJSONUseNumber([]byte(item.Raw), &msg)
			found = strings.Contains(extractTextFromContent(msg["content"]), codexImageGenerationBridgeMarker)
			if decodeErr != nil || found {
				return false
			}
		}
		items = append(items, item.Raw)
		return true
	})
	if decodeErr != nil || found {
		return body, false, decodeErr
	}
	message, err := marshalOpenAIUpstreamJSON(newCodexDeveloperInputMessage(codexImageGenerationBridgeText))
	if err != nil {
		return nil, false, err
	}
	return replaceOpenAIRawInput(body, input, slices.Insert(items, at, string(message))), true, nil
}

// rewriteCodexRawInputArray 保留 input 内的原有分隔符及未改写项的字节。
func rewriteCodexRawInputArray(body []byte, input gjson.Result, at int, prefix string) ([]byte, error) {
	type inputEdit struct {
		start, end int
		text       string
	}
	var edits []inputEdit
	size := len(input.Raw)
	index, lastEnd := 0, 1
	var rewriteErr error
	gjson.Parse(input.Raw).ForEach(func(_, item gjson.Result) bool {
		if index == at && prefix != "" {
			edits = append(edits, inputEdit{item.Index, item.Index, prefix + ","})
			size += len(prefix) + 1
		}
		lastEnd = item.Index + len(item.Raw)
		if item.IsObject() && item.Get("role").String() == "system" {
			var rewritten string
			rewritten, rewriteErr = rewriteCodexSystemItemRaw(item, index)
			if rewriteErr != nil {
				return false
			}
			edits = append(edits, inputEdit{item.Index, lastEnd, rewritten})
			size += len(rewritten) - len(item.Raw)
		}
		index++
		return true
	})
	if rewriteErr != nil {
		return body, rewriteErr
	}
	if index == at && prefix != "" {
		if index > 0 {
			prefix = "," + prefix
		}
		edits = append(edits, inputEdit{lastEnd, lastEnd, prefix})
		size += len(prefix)
	}

	inputEnd := input.Index + len(input.Raw)
	splice := input.Index > 0 && inputEnd <= len(body) && !hasDuplicateJSONObjectKeys(parseRawJSONView(body))
	if splice {
		size += len(body) - len(input.Raw)
	}
	result := make([]byte, 0, size)
	if splice {
		result = append(result, body[:input.Index]...)
	}
	offset := 0
	for _, edit := range edits {
		result = append(result, input.Raw[offset:edit.start]...)
		result = append(result, edit.text...)
		offset = edit.end
	}
	result = append(result, input.Raw[offset:]...)
	if splice {
		return append(result, body[inputEnd:]...), nil
	}
	next, err := sjson.SetRawBytes(body, "input", result)
	if err != nil {
		return body, fmt.Errorf("set codex input: %w", err)
	}
	return next, nil
}

func codexRawItemHasOfficialBasePrompt(item gjson.Result) bool {
	text := item.Get("content")
	if text.IsArray() {
		text = text.Get("0.text")
	}
	return text.Type == gjson.String && isCodexOfficialBasePrompt(text.String())
}

// rewriteCodexInstructionsRaw rewrites non-compact raw Codex bodies (HTTP
// passthrough and Responses WebSocket) in place without disturbing untouched
// fields such as tools: system messages become developer, and missing base
// prompt + client instructions move into leading developer input. Official
// Codex CLI frames already carrying the base prompt return body unchanged
// without copying input.
func rewriteCodexInstructionsRaw(account *Account, body []byte) ([]byte, error) {
	if account == nil || !account.UsesOpenAICodexProtocol() || account.Platform == PlatformGrok {
		return body, nil
	}
	return rewriteCodexInstructionsRawWithBasePrompt(body, func(model string) string {
		return codexOutboundBasePrompt(account, model)
	})
}

func rewriteCodexInstructionsRawWithBasePrompt(body []byte, resolveBase func(model string) string) ([]byte, error) {
	root := parseRawJSONView(body)
	instructions := root.Get("instructions")
	var instructionsValue any
	if instructions.Exists() {
		text, isString, err := decodeCodexJSONString(instructions)
		if err != nil {
			return body, fmt.Errorf("decode codex instructions: %w", err)
		}
		if isString {
			instructionsValue = text
		}
	}

	prev := root.Get("previous_response_id")
	continuation := prev.Type == gjson.String && strings.TrimSpace(prev.String()) != ""
	input := root.Get("input")
	inputIsArray := input.IsArray()
	inputSupported := !input.Exists() || input.Type == gjson.Null || input.Type == gjson.String || inputIsArray

	at := 0
	inLeadingAdditionalTools := true
	inLeadingPrefix := true
	inputHasBase := false
	hasSystem := false
	if inputIsArray {
		input.ForEach(func(_, item gjson.Result) bool {
			if !item.IsObject() {
				inLeadingAdditionalTools = false
				inLeadingPrefix = false
				return true
			}
			if item.Get("type").String() == "additional_tools" {
				if inLeadingAdditionalTools {
					at++
				}
				return true
			}
			inLeadingAdditionalTools = false
			role := item.Get("role").String()
			if role == "system" {
				hasSystem = true
			}
			if inLeadingPrefix {
				if role == "developer" || role == "system" {
					if !inputHasBase && codexRawItemHasOfficialBasePrompt(item) {
						inputHasBase = true
					}
				} else {
					inLeadingPrefix = false
				}
			}
			return true
		})
	}

	basePrompt := ""
	if !continuation && inputSupported && !inputHasBase && resolveBase != nil {
		model, _, err := decodeCodexJSONString(root.Get("model"))
		if err != nil {
			return body, fmt.Errorf("decode codex model: %w", err)
		}
		basePrompt = resolveBase(strings.TrimSpace(model))
	}

	deleteInstructions, prefix := planCodexInstructionsMove(instructionsValue, instructions.Exists(), inputSupported, continuation, inputHasBase, basePrompt)
	if !hasSystem && !deleteInstructions && len(prefix) == 0 {
		return body, nil
	}

	if hasSystem || len(prefix) > 0 {
		var rawPrefix []string
		for _, message := range prefix {
			raw, err := marshalOpenAIUpstreamJSON(message)
			if err != nil {
				return body, fmt.Errorf("marshal codex developer input: %w", err)
			}
			rawPrefix = append(rawPrefix, string(raw))
		}
		var next []byte
		var err error
		if inputIsArray {
			next, err = rewriteCodexRawInputArray(body, input, at, strings.Join(rawPrefix, ","))
		} else {
			if message := codexRawUserMessage(input); message != "" {
				rawPrefix = append(rawPrefix, message)
			}
			next, err = sjson.SetRawBytes(body, "input", []byte("["+strings.Join(rawPrefix, ",")+"]"))
		}
		if err != nil {
			return body, fmt.Errorf("rewrite codex input: %w", err)
		}
		body = next
	}
	if deleteInstructions {
		next, err := sjson.DeleteBytes(body, "instructions")
		if err != nil {
			return body, fmt.Errorf("delete codex instructions: %w", err)
		}
		body = next
	}
	return body, nil
}
