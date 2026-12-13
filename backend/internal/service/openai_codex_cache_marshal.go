package service

import (
	"encoding/json/jsontext"
	"maps"
	"reflect"

	"github.com/tidwall/gjson"
)

// unchangedCodexJSON reports whether raw is valid non-duplicate-key JSON whose
// decoded value matches transformed under json.Decoder UseNumber semantics.
func unchangedCodexJSON(raw gjson.Result, transformed any) bool {
	if !raw.Exists() {
		return false
	}
	data := jsontext.Value(raw.Raw)
	var original any
	return data.IsValid() && decodeOpenAIJSONUseNumber(data, &original) == nil && reflect.DeepEqual(original, transformed)
}

// marshalCodexCachePreservingRequest serializes decoded while reusing the raw
// JSON bytes of unchanged tools and input items from rawBody so key order and
// formatting stay stable across passthrough/WS and non-passthrough HTTP routes.
func marshalCodexCachePreservingRequest(rawBody []byte, decoded map[string]any) ([]byte, error) {
	input, ok := decoded["input"].([]any)
	if !ok || input == nil {
		return marshalOpenAIUpstreamJSON(decoded)
	}
	original := gjson.GetManyBytes(rawBody, "input", "tools")
	fields := maps.Clone(decoded)
	delete(fields, "input")
	tools, present := fields["tools"]
	keepTools := present && unchangedCodexJSON(original[1], tools)
	if keepTools {
		delete(fields, "tools")
	}
	out, err := marshalOpenAIUpstreamJSON(fields)
	if err != nil {
		return nil, err
	}
	out = out[:len(out)-1]
	if len(fields) > 0 {
		out = append(out, ',')
	}
	if keepTools {
		out = append(out, `"tools":`...)
		out = append(out, original[1].Raw...)
		out = append(out, ',')
	}
	out = append(out, `"input":[`...)

	rawItems := original[0].Array()
	rawDecoded := make([]any, len(rawItems))
	rawState := make([]int8, len(rawItems)) // 0=unchecked, -1=invalid, 1=decoded
	matchRaw := func(j int, target any) bool {
		if j < 0 || j >= len(rawItems) {
			return false
		}
		if rawState[j] == 0 {
			data := jsontext.Value(rawItems[j].Raw)
			var parsed any
			if data.IsValid() && decodeOpenAIJSONUseNumber(data, &parsed) == nil {
				rawDecoded[j] = parsed
				rawState[j] = 1
			} else {
				rawState[j] = -1
			}
		}
		return rawState[j] == 1 && reflect.DeepEqual(rawDecoded[j], target)
	}

	rawIdx := 0
	for i, item := range input {
		if i > 0 {
			out = append(out, ',')
		}
		if rawIdx < len(rawItems) && matchRaw(rawIdx, item) {
			out = append(out, rawItems[rawIdx].Raw...)
			rawIdx++
			continue
		}
		if rawIdx < len(rawItems) {
			inserted := false
			for k := i + 1; k < len(input) && k <= i+4; k++ {
				if matchRaw(rawIdx, input[k]) {
					inserted = true
					break
				}
			}
			if inserted {
				encoded, err := marshalOpenAIUpstreamJSON(item)
				if err != nil {
					return nil, err
				}
				out = append(out, encoded...)
				continue
			}
		}
		if rawIdx+1 < len(rawItems) && i+1 < len(input) && matchRaw(rawIdx+1, input[i+1]) {
			encoded, err := marshalOpenAIUpstreamJSON(item)
			if err != nil {
				return nil, err
			}
			out = append(out, encoded...)
			rawIdx++
			continue
		}
		matchedDeleted := false
		for j := rawIdx + 1; j < len(rawItems) && j <= rawIdx+16; j++ {
			if matchRaw(j, item) {
				out = append(out, rawItems[j].Raw...)
				rawIdx = j + 1
				matchedDeleted = true
				break
			}
		}
		if matchedDeleted {
			continue
		}
		encoded, err := marshalOpenAIUpstreamJSON(item)
		if err != nil {
			return nil, err
		}
		out = append(out, encoded...)
		if rawIdx < len(rawItems) && len(input)-i == len(rawItems)-rawIdx {
			rawIdx++
		}
	}
	return append(out, ']', '}'), nil
}
