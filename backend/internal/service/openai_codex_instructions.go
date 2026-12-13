package service

import (
	"slices"
	"strings"

	"github.com/tidwall/gjson"
)

var codexOfficialBasePromptPrefixes = []string{
	"You are Codex",
	"You are GPT-5.1 running in the Codex CLI",
	"You are GPT-5.2 running in the Codex CLI",
}

// isCodexOfficialBasePrompt reports whether text begins with an official Codex base prompt.
func isCodexOfficialBasePrompt(text string) bool {
	trimmed := strings.TrimSpace(text)
	for _, prefix := range codexOfficialBasePromptPrefixes {
		if strings.HasPrefix(trimmed, prefix) {
			return true
		}
	}
	return false
}

// codexInputHasOfficialBasePrompt reports whether the leading developer prefix
// of input (after any leading additional_tools items) already contains an
// official Codex base prompt.
func codexInputHasOfficialBasePrompt(body []byte) bool {
	found := false
	parseRawJSONView(body).Get("input").ForEach(func(_, item gjson.Result) bool {
		if item.Get("type").String() == "additional_tools" {
			return true
		}
		if item.Get("role").String() != "developer" {
			return false
		}
		text := item.Get("content")
		if text.IsArray() {
			text = text.Get("0.text")
		}
		found = text.Type == gjson.String && isCodexOfficialBasePrompt(text.String())
		return !found
	})
	return found
}

// codexInputItemsHaveOfficialBasePrompt is the decoded-slice equivalent of codexInputHasOfficialBasePrompt.
func codexInputItemsHaveOfficialBasePrompt(input []any) bool {
	for _, raw := range input {
		item, _ := raw.(map[string]any)
		if item["type"] == "additional_tools" {
			continue
		}
		if item["role"] != "developer" {
			return false
		}
		var text string
		switch content := item["content"].(type) {
		case string:
			text = content
		case []any:
			if len(content) > 0 {
				part, _ := content[0].(map[string]any)
				text, _ = part["text"].(string)
			}
		}
		if isCodexOfficialBasePrompt(text) {
			return true
		}
	}
	return false
}

// codexOutboundBasePrompt returns the official Codex base prompt for outbound
// Codex requests, or an empty string for native CN Responses upstreams.
func codexOutboundBasePrompt(account *Account, model string) string {
	if account.UsesNativeCNResponses() {
		return ""
	}
	return defaultCodexSynthInstructions(model)
}

func newCodexDeveloperInputMessage(text string) map[string]any {
	return map[string]any{
		"type":    "message",
		"role":    "developer",
		"content": []any{map[string]any{"type": "input_text", "text": text}},
	}
}

func newCodexUserInputMessage(text string) map[string]any {
	return map[string]any{"type": "message", "role": "user", "content": text}
}

func codexMutableInputSlice(reqBody map[string]any) ([]any, bool) {
	switch v := reqBody["input"].(type) {
	case nil:
		return nil, true
	case []any:
		return v, true
	case string:
		if strings.TrimSpace(v) != "" {
			return []any{newCodexUserInputMessage(v)}, true
		}
		return nil, true
	default:
		return nil, false
	}
}

// appendCodexDeveloperMessageToInput appends a developer message right after
// leading additional_tools and developer items, deduplicating by marker.
func appendCodexDeveloperMessageToInput(reqBody map[string]any, text, marker string) bool {
	if len(reqBody) == 0 || strings.TrimSpace(text) == "" {
		return false
	}
	input, ok := codexMutableInputSlice(reqBody)
	if !ok {
		return false
	}
	if marker != "" && codexInstructionsContainText(reqBody, input, marker) {
		return false
	}
	at := 0
	for at < len(input) {
		item, ok := input[at].(map[string]any)
		if !ok {
			break
		}
		if item["type"] == "additional_tools" || item["role"] == "developer" {
			at++
			continue
		}
		break
	}
	reqBody["input"] = slices.Insert(input, at, any(newCodexDeveloperInputMessage(text)))
	return true
}

func codexInstructionsContainText(reqBody map[string]any, input []any, marker string) bool {
	instructions, _ := reqBody["instructions"].(string)
	if strings.Contains(instructions, marker) {
		return true
	}
	for _, raw := range input {
		item, _ := raw.(map[string]any)
		if item["role"] != "developer" && item["role"] != "system" {
			continue
		}
		if itemType, hasType := item["type"]; hasType && itemType != "message" {
			continue
		}
		if strings.Contains(extractTextFromContent(item["content"]), marker) {
			return true
		}
	}
	return false
}

// rewriteCodexSystemMessagesToDeveloper rewrites role:"system" items in input
// to role:"developer" in place without mirroring into top-level instructions.
func rewriteCodexSystemMessagesToDeveloper(reqBody map[string]any) bool {
	input, ok := reqBody["input"].([]any)
	if !ok || len(input) == 0 {
		return false
	}
	modified := false
	for _, item := range input {
		m, ok := item.(map[string]any)
		if !ok || m["role"] != "system" {
			continue
		}
		_, hasType := m["type"]
		for key, value := range codexSystemMessageDeveloperFields(hasType, m["content"]) {
			m[key] = value
		}
		normalizeCodexSystemTextParts(m["content"])
		modified = true
	}
	return modified
}

// codexSystemMessageDeveloperFields returns the updated fields for converting a
// system item to developer: role="developer", default type="message", and
// string content wrapped as an input_text part array.
func codexSystemMessageDeveloperFields(hasType bool, content any) map[string]any {
	fields := map[string]any{"role": "developer"}
	if !hasType {
		fields["type"] = "message"
	}
	if text, ok := content.(string); ok {
		fields["content"] = []any{map[string]any{"type": "input_text", "text": text}}
	}
	return fields
}

func isCodexLegacyTextPart(partType string, hasStringText bool) bool {
	return partType == "text" && hasStringText
}

func normalizeCodexSystemTextParts(content any) {
	parts, _ := content.([]any)
	for _, raw := range parts {
		part, _ := raw.(map[string]any)
		partType, _ := part["type"].(string)
		_, hasStringText := part["text"].(string)
		if isCodexLegacyTextPart(partType, hasStringText) {
			part["type"] = "input_text"
		}
	}
}

// moveCodexInstructionsToInput prepends official basePrompt and non-empty
// top-level instructions as developer messages after leading additional_tools,
// then removes top-level instructions. Continuation requests keep non-empty
// instructions at top level and only strip blank or non-string values.
func moveCodexInstructionsToInput(reqBody map[string]any, basePrompt string) bool {
	instructions, hasInstructions := reqBody["instructions"]
	input, inputSupported := codexMutableInputSlice(reqBody)
	continuation := strings.TrimSpace(firstNonEmptyString(reqBody["previous_response_id"])) != ""
	deleteInstructions, prefix := planCodexInstructionsMove(instructions, hasInstructions, inputSupported, continuation, codexInputItemsHaveOfficialBasePrompt(input), basePrompt)
	if deleteInstructions {
		delete(reqBody, "instructions")
	}
	if len(prefix) == 0 {
		return deleteInstructions
	}
	at := 0
	for at < len(input) {
		item, _ := input[at].(map[string]any)
		if item["type"] != "additional_tools" {
			break
		}
		at++
	}
	reqBody["input"] = slices.Insert(input, at, prefix...)
	return true
}

// planCodexInstructionsMove determines whether top-level instructions should be
// deleted and which developer prefix items should be inserted after leading
// additional_tools, shared by both map and raw-byte implementations.
func planCodexInstructionsMove(instructions any, hasInstructions, inputSupported, continuation, inputHasBase bool, basePrompt string) (bool, []any) {
	text, _ := instructions.(string)
	if strings.TrimSpace(text) == "" {
		text = ""
	}
	if !inputSupported || continuation {
		return hasInstructions && text == "", nil
	}
	var prefix []any
	if strings.TrimSpace(basePrompt) != "" && !isCodexOfficialBasePrompt(text) && !inputHasBase {
		prefix = append(prefix, newCodexDeveloperInputMessage(basePrompt))
	}
	if text != "" {
		prefix = append(prefix, newCodexDeveloperInputMessage(text))
	}
	return hasInstructions, prefix
}
