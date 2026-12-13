package service

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestCodexCachePreservingRequest_ThreeTurnsNonPassthrough(t *testing.T) {
	const tools = `[{"type":"function", "name":"lookup","description":"<a&b>","parameters":{"type":"object","properties":{}}}]`
	const history = `{"type":"message", "role":"user","content":"<start&>"}`
	for _, model := range []string{"gpt-6.3-astra", "gpt-6.3-astra-2026-12-11", "gpt-6.2-sol", "gpt-6.2-astra"} {
		t.Run(model, func(t *testing.T) {
			account := instructionsEchoOAuthAccount(false)
			base := defaultCodexSynthInstructions(model)
			input := `{"type":"message","role":"system","content":"rules"},` + history
			var previous string
			for turn := 1; turn <= 3; turn++ {
				body := `{"model":"` + model + `","stream":true,"tools":` + tools + `,"input":[` + input + `]}`
				upstream := instructionsEchoUpstream("null")
				_, _, err := instructionsEchoForward(t, account, upstream, body)
				require.NoError(t, err)
				out := gjson.ParseBytes(upstream.lastBody)
				require.False(t, out.Get("instructions").Exists())
				items := out.Get("input").Array()
				require.Len(t, items, 3+2*(turn-1))
				requireCodexDeveloperInstructions(t, upstream.lastBody, 0, base)
				require.Equal(t, "developer", items[1].Get("role").String())
				require.Equal(t, "input_text", items[1].Get("content.0.type").String())
				require.Equal(t, "rules", items[1].Get("content.0.text").String())
				require.Equal(t, history, items[2].Raw)
				require.Equal(t, tools, out.Get("tools").Raw)
				prefix := strings.TrimSuffix(out.Get("input").Raw, "]")
				require.True(t, strings.HasPrefix(prefix, previous), "turn %d input prefix drifted", turn)
				previous = prefix
				input += `,{"role":"assistant","content":"ok"},{"role":"user","content":"next"}`
			}
		})
	}
}

func TestCodexCachePreservingRequest_MultiInsertModifyAndDelete(t *testing.T) {
	const rawTools = `[{"type":"function", "name":"t1","parameters":{"type":"object"}}]`
	const rawAdditionalTools = `{"type":"additional_tools", "id":"at_1","tools":[]}`
	const rawSystem = `{"type":"message", "role":"system","content":"rules"}`
	const rawUserBefore = `{"type":"message", "role":"user","content":"first"}`
	const rawOrphan = `{"type":"function_call_output", "call_id":"orphan_1","output":"dropped"}`
	const rawUserAfter = `{"type":"message", "role":"user","content":"second"}`
	raw := []byte(`{"model":"gpt-6.3-astra","instructions":"explicit","tools":` + rawTools + `,"input":[` +
		rawAdditionalTools + `,` + rawSystem + `,` + rawUserBefore + `,` + rawOrphan + `,` + rawUserAfter + `]}`)

	var decoded map[string]any
	require.NoError(t, decodeOpenAIJSONUseNumber(raw, &decoded))
	require.True(t, rewriteCodexSystemMessagesToDeveloper(decoded))
	// Simulate orphan removal between two preserved user items.
	input := decoded["input"].([]any)
	decoded["input"] = append(input[:3], input[4:]...)
	require.True(t, moveCodexInstructionsToInput(decoded, "You are Codex base"))

	out, err := marshalCodexCachePreservingRequest(raw, decoded)
	require.NoError(t, err)
	require.False(t, gjson.GetBytes(out, "instructions").Exists())
	require.Equal(t, rawTools, gjson.GetBytes(out, "tools").Raw)

	items := gjson.GetBytes(out, "input").Array()
	require.Len(t, items, 6)
	require.Equal(t, rawAdditionalTools, items[0].Raw)
	require.Equal(t, "You are Codex base", items[1].Get("content.0.text").String())
	require.Equal(t, "explicit", items[2].Get("content.0.text").String())
	require.Equal(t, "developer", items[3].Get("role").String())
	require.Equal(t, "rules", items[3].Get("content.0.text").String())
	require.Equal(t, rawUserBefore, items[4].Raw)
	require.Equal(t, rawUserAfter, items[5].Raw)
}

func TestCodexCachePreservingRequest_NeverRestoresRemovedFieldsOrDuplicateKeys(t *testing.T) {
	raw := []byte(`{"tools":[{"name":"old"}],"input":[{"role":"system","content":"A"},{"role":"user","role":"developer","content":"B"},{"role":"user","content":"C","internal_chat_message_metadata_passthrough":true}]}`)
	var transformed map[string]any
	require.NoError(t, json.Unmarshal([]byte(`{"tools":[{"name":"new"}],"input":[{"role":"developer","content":"A"},{"role":"developer","content":"B"},{"role":"user","content":"C"}]}`), &transformed))
	out, err := marshalCodexCachePreservingRequest(raw, transformed)
	require.NoError(t, err)
	require.Equal(t, "new", gjson.GetBytes(out, "tools.0.name").String())
	require.Equal(t, "developer", gjson.GetBytes(out, "input.0.role").String())
	require.Equal(t, "developer", gjson.GetBytes(out, "input.1.role").String())
	require.Equal(t, 1, strings.Count(gjson.GetBytes(out, "input.1").Raw, `"role"`))
	require.NotContains(t, string(out), "internal_chat_message_metadata_passthrough")
}

func TestCodexCachePreservingRequest_FallbackOnNonArrayOrEmptyOtherFields(t *testing.T) {
	const rawItem = `{"type":"message", "role":"user","content":"hello"}`
	raw := []byte(`{"input":[` + rawItem + `]}`)
	var onlyInput map[string]any
	require.NoError(t, decodeOpenAIJSONUseNumber(raw, &onlyInput))
	out, err := marshalCodexCachePreservingRequest(raw, onlyInput)
	require.NoError(t, err)
	require.True(t, gjson.ValidBytes(out))
	require.Equal(t, rawItem, gjson.GetBytes(out, "input.0").Raw)

	nonSlice := map[string]any{"model": "gpt-6.3-astra", "input": "plain-text"}
	out2, err := marshalCodexCachePreservingRequest([]byte(`{"model":"gpt-6.3-astra","input":"plain-text"}`), nonSlice)
	require.NoError(t, err)
	require.JSONEq(t, `{"model":"gpt-6.3-astra","input":"plain-text"}`, string(out2))
}
