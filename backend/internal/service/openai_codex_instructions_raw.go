package service

import (
	"encoding/json"
	"fmt"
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
	return string(itemBytes), nil
}

// applyCodexRawInputItems replaces body's input array in a single allocation
// when input is a unique array field, falling back to sjson.SetRawBytes when
// input is absent, non-array, or preceded by duplicate top-level keys.
func applyCodexRawInputItems(body []byte, items []string) ([]byte, error) {
	root := parseRawJSONView(body)
	input := root.Get("input")
	if input.IsArray() && input.Index > 0 && input.Index+len(input.Raw) <= len(body) && !hasDuplicateJSONObjectKeys(root) {
		return replaceOpenAIRawInput(body, input, items), nil
	}
	size := 2
	for i, item := range items {
		size += len(item)
		if i > 0 {
			size++
		}
	}
	rawArray := make([]byte, 0, size)
	rawArray = append(rawArray, '[')
	for i, item := range items {
		if i > 0 {
			rawArray = append(rawArray, ',')
		}
		rawArray = append(rawArray, item...)
	}
	rawArray = append(rawArray, ']')
	next, err := sjson.SetRawBytes(body, "input", rawArray)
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
	inLeadingPrefix := true
	inputHasBase := false
	hasSystem := false
	itemCount := 0
	if inputIsArray {
		input.ForEach(func(_, item gjson.Result) bool {
			itemCount++
			if !item.IsObject() {
				inLeadingPrefix = false
				return true
			}
			if item.Get("type").String() == "additional_tools" {
				if inLeadingPrefix {
					at++
				}
				return true
			}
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
	if !continuation && inputSupported && !inputHasBase {
		model, _, err := decodeCodexJSONString(root.Get("model"))
		if err != nil {
			return body, fmt.Errorf("decode codex model: %w", err)
		}
		basePrompt = codexOutboundBasePrompt(account, strings.TrimSpace(model))
	}

	deleteInstructions, prefix := planCodexInstructionsMove(instructionsValue, instructions.Exists(), inputSupported, continuation, inputHasBase, basePrompt)
	if !hasSystem && !deleteInstructions && len(prefix) == 0 {
		return body, nil
	}

	var items []string
	if hasSystem || len(prefix) > 0 {
		switch {
		case inputIsArray:
			items = make([]string, 0, itemCount)
			idx := 0
			var rewriteErr error
			input.ForEach(func(_, item gjson.Result) bool {
				if item.IsObject() && item.Get("role").String() == "system" {
					rewritten, err := rewriteCodexSystemItemRaw(item, idx)
					if err != nil {
						rewriteErr = err
						return false
					}
					items = append(items, rewritten)
				} else {
					items = append(items, item.Raw)
				}
				idx++
				return true
			})
			if rewriteErr != nil {
				return body, rewriteErr
			}
		case input.Type == gjson.String && strings.TrimSpace(input.String()) != "":
			items = []string{`{"type":"message","role":"user","content":` + input.Raw + `}`}
		}
	}

	if deleteInstructions {
		next, err := sjson.DeleteBytes(body, "instructions")
		if err != nil {
			return body, fmt.Errorf("delete codex instructions: %w", err)
		}
		body = next
	}
	if !hasSystem && len(prefix) == 0 {
		return body, nil
	}

	merged := items
	if len(prefix) > 0 {
		merged = make([]string, 0, len(items)+len(prefix))
		merged = append(merged, items[:at]...)
		for _, message := range prefix {
			raw, err := marshalOpenAIUpstreamJSON(message)
			if err != nil {
				return body, fmt.Errorf("marshal codex developer input: %w", err)
			}
			merged = append(merged, string(raw))
		}
		merged = append(merged, items[at:]...)
	}
	return applyCodexRawInputItems(body, merged)
}

// rewriteCodexSystemMessagesToDeveloperRaw rewrites role:"system" input items
// to role:"developer" on raw request bytes without re-encoding untouched items.
func rewriteCodexSystemMessagesToDeveloperRaw(body []byte) ([]byte, error) {
	input := parseRawJSONView(body).Get("input")
	if !input.IsArray() {
		return body, nil
	}
	hasSystem := false
	count := 0
	input.ForEach(func(_, item gjson.Result) bool {
		count++
		if item.IsObject() && item.Get("role").String() == "system" {
			hasSystem = true
		}
		return true
	})
	if !hasSystem {
		return body, nil
	}
	items := make([]string, 0, count)
	index := 0
	var rewriteErr error
	input.ForEach(func(_, item gjson.Result) bool {
		if item.IsObject() && item.Get("role").String() == "system" {
			rewritten, err := rewriteCodexSystemItemRaw(item, index)
			if err != nil {
				rewriteErr = err
				return false
			}
			items = append(items, rewritten)
		} else {
			items = append(items, item.Raw)
		}
		index++
		return true
	})
	if rewriteErr != nil {
		return body, rewriteErr
	}
	return applyCodexRawInputItems(body, items)
}

// moveCodexInstructionsToInputRaw moves top-level instructions and missing
// basePrompt into leading developer input on raw request bytes.
func moveCodexInstructionsToInputRaw(body []byte, basePrompt string) ([]byte, error) {
	root := parseRawJSONView(body)
	instructions := root.Get("instructions")
	var instructionsValue any
	text, isString, err := decodeCodexJSONString(instructions)
	if err != nil {
		return body, fmt.Errorf("decode codex instructions: %w", err)
	}
	if isString {
		instructionsValue = text
	}
	input := root.Get("input")
	inputIsArray := input.IsArray()
	inputSupported := !input.Exists() || input.Type == gjson.Null || input.Type == gjson.String || inputIsArray
	prev := root.Get("previous_response_id")
	continuation := prev.Type == gjson.String && strings.TrimSpace(prev.String()) != ""

	at := 0
	inLeadingPrefix := true
	inputHasBase := false
	count := 0
	if inputIsArray {
		input.ForEach(func(_, item gjson.Result) bool {
			count++
			if !inLeadingPrefix {
				return true
			}
			if item.Get("type").String() == "additional_tools" {
				at++
				return true
			}
			if item.Get("role").String() == "developer" {
				if !inputHasBase && codexRawItemHasOfficialBasePrompt(item) {
					inputHasBase = true
				}
			} else {
				inLeadingPrefix = false
			}
			return true
		})
	}

	deleteInstructions, prefix := planCodexInstructionsMove(instructionsValue, instructions.Exists(), inputSupported, continuation, inputHasBase, basePrompt)
	if !deleteInstructions && len(prefix) == 0 {
		return body, nil
	}

	var items []string
	if len(prefix) > 0 {
		switch {
		case inputIsArray:
			items = make([]string, 0, count)
			input.ForEach(func(_, item gjson.Result) bool {
				items = append(items, item.Raw)
				return true
			})
		case input.Type == gjson.String && strings.TrimSpace(input.String()) != "":
			items = []string{`{"type":"message","role":"user","content":` + input.Raw + `}`}
		}
	}

	if deleteInstructions {
		next, err := sjson.DeleteBytes(body, "instructions")
		if err != nil {
			return body, fmt.Errorf("delete codex instructions: %w", err)
		}
		body = next
	}
	if len(prefix) == 0 {
		return body, nil
	}

	merged := make([]string, 0, len(items)+len(prefix))
	merged = append(merged, items[:at]...)
	for _, message := range prefix {
		raw, err := marshalOpenAIUpstreamJSON(message)
		if err != nil {
			return body, fmt.Errorf("marshal codex developer input: %w", err)
		}
		merged = append(merged, string(raw))
	}
	merged = append(merged, items[at:]...)
	return applyCodexRawInputItems(body, merged)
}
