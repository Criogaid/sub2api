package service

import (
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"
)

// normalizeOpenAIWSCodexStringInput 把 WS response.create 里字符串形式的 input
// 转成 ChatGPT codex 后端要求的 message 列表。
// 续接重放和前缀比较使用同一种表示。保留客户端字符串的原始转义，空白输入对应空列表。
func normalizeOpenAIWSCodexStringInput(payload []byte) ([]byte, bool, error) {
	input := parseRawJSONView(payload).Get("input")
	if input.Type != gjson.String {
		return payload, false, nil
	}
	next, err := sjson.SetRawBytes(payload, "input", []byte("["+codexRawUserMessage(input)+"]"))
	if err != nil {
		return payload, false, err
	}
	return next, true, nil
}
