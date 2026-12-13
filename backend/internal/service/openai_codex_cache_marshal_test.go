package service

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

func TestOpenAIRequestBodyMapPreservesNumberAndJSONSemantics(t *testing.T) {
	for _, raw := range []string{
		`{"input":[{"id":900719925474099312345,"v":[1.00,-0,2e+10,null,true,"\uD800"]}],"model":"x"}`,
		`{"a":{"nested":[1]},"a":{"other":false},"n":null,"n":42}`,
		`{"n":1,"n":"text","k":3.14159265358979323846}`,
		`{"input":[]}{}`, `{"input": [1,]}`, `[]`, `null`,
	} {
		var want map[string]any
		err := decodeOpenAIJSONUseNumber([]byte(raw), &want)
		got, gotErr := getOpenAIRequestBodyMap(nil, []byte(raw))
		if err != nil {
			require.Error(t, gotErr)
			continue
		}
		require.NoError(t, gotErr)
		require.Equal(t, want, got)
	}
}

func unchangedCodexJSON(raw []byte, transformed any) bool {
	dec := jsontext.NewDecoder(bytes.NewBuffer(nil))
	return unchangedCodexJSONWithDecoder(dec, raw, transformed)
}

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

	t.Run("20 consecutive deletions keep surviving raw items", func(t *testing.T) {
		var rawList []string
		rawList = append(rawList, rawUserBefore)
		for i := 0; i < 20; i++ {
			rawList = append(rawList, fmt.Sprintf(`{"type":"function_call_output", "call_id":"orphan_%d","output":"drop"}`, i))
		}
		rawList = append(rawList, rawUserAfter)
		raw20 := []byte(`{"model":"gpt-6.3-astra","input":[` + strings.Join(rawList, ",") + `]}`)
		var decoded20 map[string]any
		require.NoError(t, decodeOpenAIJSONUseNumber(raw20, &decoded20))
		in := decoded20["input"].([]any)
		decoded20["input"] = []any{in[0], in[len(in)-1]}
		out20, err := marshalCodexCachePreservingRequest(raw20, decoded20)
		require.NoError(t, err)
		got := gjson.GetBytes(out20, "input").Array()
		require.Len(t, got, 2)
		require.Equal(t, rawUserBefore, got[0].Raw)
		require.Equal(t, rawUserAfter, got[1].Raw)
	})
}

func TestCodexCachePreservingRequest_ForwardLongOrphanDeletion(t *testing.T) {
	const before = `{"type":"message", "role":"user","content":"before"}`
	const after = `{"\u0072ole":"assistant", "type":"message","content":"after"}`
	const last = `{"content":"next", "type":"message", "role":"user"}`
	for _, orphanCount := range []int{65, 4096} {
		t.Run(fmt.Sprint(orphanCount), func(t *testing.T) {
			var body strings.Builder
			body.WriteString(`{"model":"gpt-6.3-astra","stream":true,"input":[` + before)
			for i := 0; i < orphanCount; i++ {
				fmt.Fprintf(&body, `,{"type":"function_call_output","call_id":"orphan_%d","output":"drop"}`, i)
			}
			body.WriteString(`,` + after + `,` + last + `]}`)

			upstream := instructionsEchoUpstream("null")
			_, _, err := instructionsEchoForward(t, instructionsEchoOAuthAccount(false), upstream, body.String())
			require.NoError(t, err)

			items := gjson.GetBytes(upstream.lastBody, "input").Array()
			require.Len(t, items, 4)
			require.Equal(t, before, items[1].Raw)
			require.Equal(t, after, items[2].Raw)
			require.Equal(t, last, items[3].Raw)
		})
	}
}

func TestCodexCachePreservingRequest_ManyEditsAndLongDeletions(t *testing.T) {
	const changedCount = 2048
	const deleted = `"deleted",`
	const first = `{"z":1.0, "a":[{"\u0078":9007199254740993,"n":"<tag>"}]}`
	const second = `{"a": [{"n":"\u003ctag>","x":9007199254740993}], "z":1.0}`
	const invalid = `{"a":{"x":0,"\u0078":1}},{"b":"\uD800"},{"n":1},{"nil": null},`
	raw := []byte(`{"input":[` + strings.Repeat(`{"v":"old"},`, changedCount) + strings.Repeat(deleted, 128) +
		invalid + first + `,` + strings.Repeat(deleted, 128) + second + `]}`)

	var decoded map[string]any
	const reencoded = `{"a":{"x":1}},{"b":"�"},{"n":1.0},{"nil":null},`
	const changed = `{"v":"new"},`
	err := decodeOpenAIJSONUseNumber([]byte(`{"input":[`+strings.Repeat(changed, changedCount)+reencoded+first+`,`+second+`]}`), &decoded)
	require.NoError(t, err)
	decoded["input"].([]any)[changedCount+3].(map[string]any)["nil"] = []any(nil)

	out, err := marshalCodexCachePreservingRequest(raw, decoded)
	require.NoError(t, err)
	require.Equal(t, `[`+strings.Repeat(changed, changedCount)+reencoded+first+`,`+second+`]`, gjson.GetBytes(out, "input").Raw)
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

func TestCodexCachePreservingRequest_StreamingEqualityEdgeCases(t *testing.T) {
	t.Run("nested duplicate keys rejected", func(t *testing.T) {
		raw := []byte(`{"input":[{"role":"user","meta":{"x":1,"x":2}}]}`)
		var decoded map[string]any
		require.NoError(t, decodeOpenAIJSONUseNumber(raw, &decoded))
		out, err := marshalCodexCachePreservingRequest(raw, decoded)
		require.NoError(t, err)
		require.Equal(t, `{"x":2}`, gjson.GetBytes(out, "input.0.meta").Raw)
	})

	t.Run("escaped duplicate keys rejected", func(t *testing.T) {
		raw := []byte(`{"input":[{"role":"user","\u0072ole":"developer","content":"ok"}]}`)
		var decoded map[string]any
		require.NoError(t, decodeOpenAIJSONUseNumber(raw, &decoded))
		out, err := marshalCodexCachePreservingRequest(raw, decoded)
		require.NoError(t, err)
		item := gjson.GetBytes(out, "input.0").Raw
		require.Equal(t, 1, strings.Count(item, `"role"`))
		require.Equal(t, "developer", gjson.GetBytes(out, "input.0.role").String())
	})

	t.Run("escaped single key preserved verbatim", func(t *testing.T) {
		const rawItem = `{"\u0072ole":"user", "content":"ok"}`
		raw := []byte(`{"input":[` + rawItem + `]}`)
		var decoded map[string]any
		require.NoError(t, decodeOpenAIJSONUseNumber(raw, &decoded))
		out, err := marshalCodexCachePreservingRequest(raw, decoded)
		require.NoError(t, err)
		require.Equal(t, rawItem, gjson.GetBytes(out, "input.0").Raw)
	})

	t.Run("large integer precision preserved and number spelling mismatch rejected", func(t *testing.T) {
		const rawItem = `{"role":"user", "big":9007199254740993}`
		raw := []byte(`{"input":[` + rawItem + `,{"role":"user","n":1}]}`)
		var decoded map[string]any
		require.NoError(t, decodeOpenAIJSONUseNumber(raw, &decoded))
		decoded["input"].([]any)[1].(map[string]any)["n"] = json.Number("1.0")
		out, err := marshalCodexCachePreservingRequest(raw, decoded)
		require.NoError(t, err)
		require.Equal(t, rawItem, gjson.GetBytes(out, "input.0").Raw)
		require.Equal(t, "1.0", gjson.GetBytes(out, "input.1.n").Raw)
	})

	t.Run("lone surrogate rejected and re-encoded", func(t *testing.T) {
		raw := []byte(`{"input":[{"role":"user", "content":"\uD800"}]}`)
		var decoded map[string]any
		require.NoError(t, decodeOpenAIJSONUseNumber(raw, &decoded))
		out, err := marshalCodexCachePreservingRequest(raw, decoded)
		require.NoError(t, err)
		require.NotContains(t, string(out), `\uD800`)
	})

	t.Run("missing vs null and nil vs empty containers", func(t *testing.T) {
		require.False(t, unchangedCodexJSON([]byte(`{"a":null}`), map[string]any{}))
		require.False(t, unchangedCodexJSON([]byte(`{}`), map[string]any{"a": nil}))
		require.False(t, unchangedCodexJSON([]byte(`[]`), []any(nil)))
		require.False(t, unchangedCodexJSON([]byte(`{}`), map[string]any(nil)))
		require.True(t, unchangedCodexJSON([]byte(`[]`), []any{}))
		require.True(t, unchangedCodexJSON([]byte(`{}`), map[string]any{}))
		require.False(t, unchangedCodexJSON([]byte(`{"a":1}{"b":2}`), map[string]any{"a": json.Number("1")}))
	})
}

func TestCodexInstructionsRaw_MultiSystemAndEdgeCases(t *testing.T) {
	account := instructionsEchoOAuthAccount(false)
	const model = "gpt-6.3-astra"
	basePrompt := defaultCodexSynthInstructions(model)

	t.Run("10 system messages rewritten with single base prompt", func(t *testing.T) {
		var items []string
		for i := 0; i < 10; i++ {
			items = append(items, fmt.Sprintf(`{"role":"system","content":"rule-%d"}`, i))
		}
		items = append(items, `{"type":"message","role":"user","content":"hi"}`)
		body := []byte(`{"model":"` + model + `","instructions":"extra","input":[` + strings.Join(items, ",") + `]}`)
		out, err := rewriteCodexInstructionsRaw(account, body)
		require.NoError(t, err)
		require.False(t, gjson.GetBytes(out, "instructions").Exists())
		got := gjson.GetBytes(out, "input").Array()
		require.Len(t, got, 13)
		requireCodexDeveloperInstructions(t, out, 0, basePrompt)
		requireCodexDeveloperInstructions(t, out, 1, "extra")
		for i := 0; i < 10; i++ {
			require.Equal(t, "developer", got[i+2].Get("role").String())
			require.Equal(t, fmt.Sprintf("rule-%d", i), got[i+2].Get("content.0.text").String())
		}
		require.Equal(t, "user", got[12].Get("role").String())
	})

	t.Run("leading system message with official base prompt avoids duplicate", func(t *testing.T) {
		body := []byte(`{"model":"` + model + `","input":[{"role":"system","content":"You are Codex, custom"},{"role":"user","content":"hi"}]}`)
		out, err := rewriteCodexInstructionsRaw(account, body)
		require.NoError(t, err)
		got := gjson.GetBytes(out, "input").Array()
		require.Len(t, got, 2)
		require.Equal(t, "developer", got[0].Get("role").String())
		require.Equal(t, "You are Codex, custom", got[0].Get("content.0.text").String())
	})

	t.Run("continuation with explicit instructions returns slice unchanged", func(t *testing.T) {
		body := []byte(`{"model":"` + model + `","previous_response_id":"resp_1","instructions":"keep","input":[{"role":"user","content":"hi"}]}`)
		out, err := rewriteCodexInstructionsRaw(account, body)
		require.NoError(t, err)
		require.Equal(t, string(body), string(out))
	})

	t.Run("continuation with whitespace instructions deletes only instructions", func(t *testing.T) {
		const rawInput = `[{"type":"message", "role":"user","content":"hi"}]`
		body := []byte(`{"model":"` + model + `","previous_response_id":"resp_1","instructions":"  ","input":` + rawInput + `}`)
		out, err := rewriteCodexInstructionsRaw(account, body)
		require.NoError(t, err)
		require.False(t, gjson.GetBytes(out, "instructions").Exists())
		require.Equal(t, rawInput, gjson.GetBytes(out, "input").Raw)
	})

	t.Run("missing input field creates input array", func(t *testing.T) {
		body := []byte(`{"model":"` + model + `","instructions":"rules"}`)
		out, err := rewriteCodexInstructionsRaw(account, body)
		require.NoError(t, err)
		require.False(t, gjson.GetBytes(out, "instructions").Exists())
		got := gjson.GetBytes(out, "input").Array()
		require.Len(t, got, 2)
		requireCodexDeveloperInstructions(t, out, 0, basePrompt)
		requireCodexDeveloperInstructions(t, out, 1, "rules")
	})
}

func buildCodexBenchmarkBody(historyItems int, systemCount int, includeOfficialBase bool, extraInstructions string) []byte {
	var toolsBuf strings.Builder
	toolsBuf.WriteByte('[')
	for i := 0; i < 60; i++ {
		if i > 0 {
			toolsBuf.WriteByte(',')
		}
		fmt.Fprintf(&toolsBuf, `{"type":"function","name":"tool_%d","description":"%s","parameters":{"type":"object","properties":{"arg":{"type":"string"}}}}`,
			i, strings.Repeat("tool-desc-", 70))
	}
	toolsBuf.WriteByte(']')

	var inputBuf strings.Builder
	inputBuf.WriteByte('[')
	wrote := false
	appendItem := func(item string) {
		if wrote {
			inputBuf.WriteByte(',')
		}
		inputBuf.WriteString(item)
		wrote = true
	}
	if includeOfficialBase {
		appendItem(`{"type":"message","role":"developer","content":[{"type":"input_text","text":"You are Codex, an agent based on GPT-6."}]}`)
	}
	for i := 0; i < systemCount; i++ {
		appendItem(fmt.Sprintf(`{"role":"system","content":"system rule %d"}`, i))
	}
	payloadText := strings.Repeat("history-content-", 120)
	for i := 0; i < historyItems; i++ {
		role := "user"
		if i%2 == 1 {
			role = "assistant"
		}
		appendItem(fmt.Sprintf(`{"type":"message","role":%q,"content":"%s-%d"}`, role, payloadText, i))
	}
	inputBuf.WriteByte(']')

	var body strings.Builder
	body.WriteString(`{"model":"gpt-6.3-astra","stream":true,"tools":`)
	body.WriteString(toolsBuf.String())
	if extraInstructions != "" {
		fmt.Fprintf(&body, `,"instructions":%q`, extraInstructions)
	}
	body.WriteString(`,"input":`)
	body.WriteString(inputBuf.String())
	body.WriteByte('}')
	return []byte(body.String())
}

func BenchmarkCodexInstructionsRaw_OfficialFastPath(b *testing.B) {
	account := instructionsEchoOAuthAccount(false)
	body := buildCodexBenchmarkBody(200, 0, true, "")
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := rewriteCodexInstructionsRaw(account, body)
		if err != nil || len(out) == 0 {
			b.Fatalf("unexpected error=%v len=%d", err, len(out))
		}
	}
}

func BenchmarkCodexInstructionsRaw_Rewrite10Systems(b *testing.B) {
	account := instructionsEchoOAuthAccount(false)
	body := buildCodexBenchmarkBody(200, 10, false, "extra instructions")
	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := rewriteCodexInstructionsRaw(account, body)
		if err != nil || len(out) == 0 {
			b.Fatalf("unexpected error=%v len=%d", err, len(out))
		}
	}
}

func BenchmarkMarshalCodexCachePreservingRequest_200Items(b *testing.B) {
	raw := buildCodexBenchmarkBody(200, 0, false, "extra instructions")
	var decoded map[string]any
	if err := decodeOpenAIJSONUseNumber(raw, &decoded); err != nil {
		b.Fatal(err)
	}
	moveCodexInstructionsToInput(decoded, "You are Codex base")
	b.ReportAllocs()
	b.SetBytes(int64(len(raw)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		out, err := marshalCodexCachePreservingRequest(raw, decoded)
		if err != nil || len(out) == 0 {
			b.Fatalf("unexpected error=%v len=%d", err, len(out))
		}
	}
}
