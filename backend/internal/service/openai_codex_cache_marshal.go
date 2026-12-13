package service

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"hash/maphash"
	"io"
	"maps"
	"slices"

	"github.com/tidwall/gjson"
)

// unchangedCodexJSONWithDecoder checks strict RFC 7493 JSON validity (rejecting
// duplicate keys, lone surrogates, and trailing tokens) and semantic equality
// against transformed without allocating a second object tree.
func unchangedCodexJSONWithDecoder(dec *jsontext.Decoder, raw []byte, transformed any) bool {
	if len(raw) == 0 {
		return false
	}
	dec.Reset(bytes.NewBuffer(raw))
	if !codexJSONEquals(dec, transformed) {
		return false
	}
	_, err := dec.ReadToken()
	return errors.Is(err, io.EOF)
}

func codexJSONEquals(dec *jsontext.Decoder, v any) bool {
	tok, err := dec.ReadToken()
	if err != nil {
		return false
	}
	switch tok.Kind() {
	case 'n':
		return v == nil
	case 't':
		b, ok := v.(bool)
		return ok && b
	case 'f':
		b, ok := v.(bool)
		return ok && !b
	case '"':
		s, ok := v.(string)
		return ok && tok.String() == s
	case '0':
		num, ok := v.(json.Number)
		return ok && tok.String() == string(num)
	case '[':
		arr, ok := v.([]any)
		if !ok || arr == nil {
			return false
		}
		for i := 0; i < len(arr); i++ {
			if dec.PeekKind() == ']' || !codexJSONEquals(dec, arr[i]) {
				return false
			}
		}
		end, err := dec.ReadToken()
		return err == nil && end.Kind() == ']'
	case '{':
		m, ok := v.(map[string]any)
		if !ok || m == nil {
			return false
		}
		matched := 0
		for dec.PeekKind() != '}' {
			keyTok, err := dec.ReadToken()
			if err != nil || keyTok.Kind() != '"' {
				return false
			}
			val, exists := m[keyTok.String()]
			if !exists {
				return false
			}
			matched++
			if !codexJSONEquals(dec, val) {
				return false
			}
		}
		end, err := dec.ReadToken()
		return err == nil && end.Kind() == '}' && matched == len(m)
	default:
		return false
	}
}

// codexRawItemIndex indexes the remaining items once when local alignment fails.
// The keys normalize object order and string escapes and preserve number spelling.
type codexRawItemIndex struct {
	positions map[uint64][]int
	seed      maphash.Seed
	buf       bytes.Buffer
	enc       jsontext.Encoder
}

func (idx *codexRawItemIndex) encodeKey(raw []byte) error {
	idx.buf.Reset()
	idx.enc.Reset(&idx.buf, jsontext.ReorderRawObjects(true))
	return idx.enc.WriteValue(raw)
}

func (idx *codexRawItemIndex) find(dec *jsontext.Decoder, item any, encoded []byte, rawItems [][]byte, start int) int {
	if idx.positions == nil {
		idx.seed = maphash.MakeSeed()
		idx.positions = make(map[uint64][]int, len(rawItems)-start)
		for i := start; i < len(rawItems); i++ {
			if err := idx.encodeKey(rawItems[i]); err != nil {
				// A malformed value cannot be reused.
				continue
			}
			key := maphash.Bytes(idx.seed, idx.buf.Bytes())
			idx.positions[key] = append(idx.positions[key], i)
		}
	}
	if err := idx.encodeKey(encoded); err != nil {
		return -1
	}
	positions := idx.positions[maphash.Bytes(idx.seed, idx.buf.Bytes())]
	at, _ := slices.BinarySearch(positions, start)
	// Hashes only locate candidates. Validate the original bytes even for
	// colliding keys or distinct Go values with identical JSON encodings.
	for _, pos := range positions[at:] {
		if unchangedCodexJSONWithDecoder(dec, rawItems[pos], item) {
			return pos
		}
	}
	return -1
}

// marshalCodexCachePreservingRequest serializes decoded while reusing the raw
// JSON bytes of unchanged tools and input items from rawBody so key order and
// formatting stay stable across passthrough/WS and non-passthrough HTTP routes.
func marshalCodexCachePreservingRequest(rawBody []byte, decoded map[string]any) ([]byte, error) {
	input, ok := decoded["input"].([]any)
	if !ok || input == nil {
		return marshalOpenAIUpstreamJSON(decoded)
	}
	root := parseRawJSONView(rawBody)
	originalInput := root.Get("input")
	originalTools := root.Get("tools")

	var rawTools []byte
	if originalTools.Exists() {
		rawTools = openAIWSRawMessageFromResult(rawBody, originalTools)
	}
	dec := jsontext.NewDecoder(bytes.NewBuffer(nil))

	fields := maps.Clone(decoded)
	delete(fields, "input")
	tools, present := fields["tools"]
	keepTools := present && unchangedCodexJSONWithDecoder(dec, rawTools, tools)
	if keepTools {
		delete(fields, "tools")
	}
	fieldsBytes, err := marshalOpenAIUpstreamJSON(fields)
	if err != nil {
		return nil, err
	}

	var rawItems [][]byte
	if originalInput.IsArray() {
		rawItems = make([][]byte, 0, len(input))
		originalInput.ForEach(func(_, item gjson.Result) bool {
			rawItems = append(rawItems, openAIWSRawMessageFromResult(rawBody, item))
			return true
		})
	}

	capHint := len(fieldsBytes) + 16
	if keepTools {
		capHint += len(rawTools) + 10
	}
	if len(input) >= len(rawItems) {
		capHint += len(originalInput.Raw) + 64
		if extra := len(input) - len(rawItems); extra > 0 {
			capHint += extra * 160
			for i := 0; i < len(input) && i < extra+2; i++ {
				if m, ok := input[i].(map[string]any); ok && m["role"] == "developer" {
					capHint += len(extractTextFromContent(m["content"]))
				}
			}
		}
	} else {
		capHint += len(originalInput.Raw)/2 + 64
	}
	out := make([]byte, 0, capHint)
	out = append(out, fieldsBytes[:len(fieldsBytes)-1]...)
	if len(fields) > 0 {
		out = append(out, ',')
	}
	if keepTools {
		out = append(out, `"tools":`...)
		out = append(out, rawTools...)
		out = append(out, ',')
	}
	out = append(out, `"input":[`...)

	var rawIndex codexRawItemIndex
	rawIdx := 0
	// Stay on indexed lookups after a miss to avoid rereading the same raw item.
	aligned := true
	for i, item := range input {
		if i > 0 {
			out = append(out, ',')
		}
		locallyMatched := false
		if aligned && rawIdx < len(rawItems) {
			if unchangedCodexJSONWithDecoder(dec, rawItems[rawIdx], item) {
				out = append(out, rawItems[rawIdx]...)
				rawIdx++
				continue
			}
			for k := i + 1; k < len(input) && k <= i+4; k++ {
				if unchangedCodexJSONWithDecoder(dec, rawItems[rawIdx], input[k]) {
					locallyMatched = true
					break
				}
			}
			if !locallyMatched && rawIdx+1 < len(rawItems) && i+1 < len(input) && unchangedCodexJSONWithDecoder(dec, rawItems[rawIdx+1], input[i+1]) {
				rawIdx++
				locallyMatched = true
			}
		}
		encoded, err := marshalOpenAIUpstreamJSON(item)
		if err != nil {
			return nil, err
		}
		if !locallyMatched && rawIdx < len(rawItems) {
			match := rawIndex.find(dec, item, encoded, rawItems, rawIdx)
			aligned = match >= 0
			if aligned {
				out = append(out, rawItems[match]...)
				rawIdx = match + 1
				continue
			}
		}
		out = append(out, encoded...)
	}
	return append(out, ']', '}'), nil
}
