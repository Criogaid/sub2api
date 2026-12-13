//go:build unit

package service

import (
	"context"
	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
	"net/http/httptest"
	"testing"
	"time"
)

func TestOpenAITextTiming(t *testing.T) {
	for _, transport := range []string{"http", "passthrough"} {
		t.Run(transport, func(t *testing.T) {
			c, _ := gin.CreateTestContext(httptest.NewRecorder())
			c.Request = httptest.NewRequest("POST", "/v1/responses", nil)
			c.Request.Header.Set("User-Agent", "codex_cli_rs/0.98.0")
			SetOpenAIClientTransport(c, OpenAIClientTransportHTTP)
			start := time.Now().Add(-time.Second)
			BeginOpenAITextTiming(c, start)
			svc := &OpenAIGatewayService{cfg: &config.Config{}, httpUpstream: instructionsEchoUpstream("null")}
			_, err := svc.Forward(context.Background(), c, instructionsEchoOAuthAccount(transport == "passthrough"), []byte(`{"model":"gpt-6.3-astra","stream":true,"input":"hi"}`))
			require.NoError(t, err)
			got := currentOpenAITextTiming(c)
			require.Equal(t, transport, got.transport)
			require.GreaterOrEqual(t, got.dispatch.Sub(start), time.Second)
			require.False(t, got.observed.Before(got.dispatch))
			require.False(t, got.flushed.Before(got.observed))
		})
	}
}

func TestOpenAITextTimingRetryAndNewTurn(t *testing.T) {
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	BeginOpenAITextTiming(c, time.Now())
	timing := currentOpenAITextTiming(c)
	timing.attempt("ws", 1)
	timing.observe("response.created", []byte(`{"delta":"ignored"}`))
	timing.observe("response.output_text.delta", []byte(`{"delta":""}`))
	timing.flush()
	require.True(t, timing.flushed.IsZero())
	timing.observe("response.output_text.delta", []byte(`{"delta":"a"}`))
	timing.attempt("ws_http", 2)
	timing.flush()
	require.True(t, timing.flushed.IsZero())
	timing.observe("response.output_text.delta", []byte(`{"delta":"b"}`))
	timing.flush()
	require.False(t, timing.flushed.IsZero())
	BeginOpenAITextTiming(c, time.Now())
	require.True(t, currentOpenAITextTiming(c).flushed.IsZero())
}
