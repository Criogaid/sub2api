package service

import (
	"github.com/Wei-Shaw/sub2api/internal/pkg/logger"
	"github.com/gin-gonic/gin"
	"github.com/tidwall/gjson"
	"time"
)

const openAITextTimingKey = "openai_text_timing"

// BeginOpenAITextTiming 从 HTTP 处理入口或收到完整 WS 消息时计时。重试沿用同一轮的起点。
func BeginOpenAITextTiming(c *gin.Context, start time.Time) {
	c.Set(openAITextTimingKey, &openAITextTiming{start: start})
}

type openAITextTiming struct {
	start, dispatch, observed, flushed time.Time
	transport                          string
	accountID                          int64
}

func currentOpenAITextTiming(c *gin.Context) *openAITextTiming {
	if c == nil {
		return nil
	}
	value, _ := c.Get(openAITextTimingKey)
	timing, _ := value.(*openAITextTiming)
	return timing
}

func (t *openAITextTiming) attempt(transport string, accountID int64) {
	if t == nil || !t.flushed.IsZero() {
		return
	}
	t.transport = transport
	t.accountID = accountID
	t.dispatch = time.Now()
	t.observed = time.Time{}
}

func (t *openAITextTiming) observe(kind string, data []byte) {
	if t == nil || kind != "response.output_text.delta" || !t.observed.IsZero() || t.dispatch.IsZero() {
		return
	}
	if delta := gjson.GetBytes(data, "delta"); delta.Type == gjson.String && delta.Str != "" {
		t.observed = time.Now()
	}
}

// HTTP 在 Flush 返回后、WS 在消息写入成功后记录。客户端接收时间只能在客户端测量。
func (t *openAITextTiming) flush() {
	if t == nil || t.observed.IsZero() || !t.flushed.IsZero() {
		return
	}
	t.flushed = time.Now()
	logger.LegacyPrintf("service.openai_gateway", "openai_text_ttft transport=%s account_id=%d pre_dispatch_us=%d upstream_to_text_us=%d text_to_flush_us=%d gateway_ttft_us=%d", t.transport, t.accountID, t.dispatch.Sub(t.start).Microseconds(), t.observed.Sub(t.dispatch).Microseconds(), t.flushed.Sub(t.observed).Microseconds(), t.flushed.Sub(t.start).Microseconds())
}
