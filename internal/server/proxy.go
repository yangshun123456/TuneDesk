package server

import (
	"bytes"
	"crypto/subtle"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
)

const (
	openAIAuthErrorJSON  = `{"error":{"message":"Invalid or missing API key","type":"authentication_error","code":"invalid_api_key"}}`
	maxProxyRewriteBytes = 32 << 20
)

// NewAuthProxy 创建一个支持 CORS 预检、可选恒定时间 Bearer Key 校验、
// 无缓冲 SSE 流式透传（FlushInterval: -1）以及上游连接取消透传的反向代理 Handler。
func NewAuthProxy(targetURL string, apiKey string) http.Handler {
	return NewAuthProxyWithDefaultModel(targetURL, apiKey, "")
}

// NewAuthProxyWithDefaultModel 在 NewAuthProxy 基础上支持为 /v1/chat/completions 与 /v1/completions
// 统一改写请求体中的 model 字段（如 mlx_lm.server 所需的 "default_model"），避免把仓库名误当作在线模型拉取。
func NewAuthProxyWithDefaultModel(targetURL string, apiKey string, defaultModel string) http.Handler {
	parsed, err := url.Parse(strings.TrimSpace(targetURL))
	if err != nil || parsed.Scheme == "" || parsed.Host == "" {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			setCORSHeaders(w.Header())
			if r.Method == http.MethodOptions {
				w.WriteHeader(http.StatusNoContent)
				return
			}
			writeOpenAIError(w, http.StatusBadGateway, "Upstream MLX server URL is invalid", "server_error", "bad_gateway")
		})
	}

	baseTransport, ok := http.DefaultTransport.(*http.Transport)
	var transport http.RoundTripper
	if ok {
		cloned := baseTransport.Clone()
		// 禁用自动解压缓冲，确保 SSE 分块即时到达客户端。
		cloned.DisableCompression = true
		transport = cloned
	}

	proxy := httputil.NewSingleHostReverseProxy(parsed)
	origDirector := proxy.Director
	proxy.Director = func(req *http.Request) {
		origDirector(req)
		req.Host = parsed.Host
		if apiKey != "" {
			// 由本地代理终结鉴权边界，避免把用户配置的 API Key 转发给上游 mlx_lm.server。
			req.Header.Del("Authorization")
		}
	}
	proxy.Transport = transport
	proxy.FlushInterval = -1
	proxy.ModifyResponse = func(resp *http.Response) error {
		setCORSHeaders(resp.Header)
		return nil
	}
	proxy.ErrorHandler = func(w http.ResponseWriter, r *http.Request, proxyErr error) {
		// 客户端主动断开/取消时无需向已关闭响应写 502。
		if r.Context().Err() != nil {
			return
		}
		setCORSHeaders(w.Header())
		msg := "Upstream MLX server is unreachable"
		if proxyErr != nil && strings.TrimSpace(proxyErr.Error()) != "" {
			msg = "Upstream MLX server is unreachable: " + proxyErr.Error()
		}
		writeOpenAIError(w, http.StatusBadGateway, msg, "server_error", "bad_gateway")
	}

	expectedKey := []byte(apiKey)

	trimmedDefaultModel := strings.TrimSpace(defaultModel)

	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// 预检请求始终放行，方便本地 OpenWebUI 或调试页面跨域接入。
		if r.Method == http.MethodOptions {
			setCORSHeaders(w.Header())
			w.WriteHeader(http.StatusNoContent)
			return
		}

		if len(expectedKey) > 0 && !verifyBearerToken(r.Header.Get("Authorization"), expectedKey) {
			setCORSHeaders(w.Header())
			w.Header().Set("Content-Type", "application/json; charset=utf-8")
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = w.Write([]byte(openAIAuthErrorJSON))
			return
		}

		if trimmedDefaultModel != "" && shouldRewriteModelPath(r) {
			rewriteRequestModel(r, trimmedDefaultModel)
		}

		// 正常透传路径的 CORS 头由 ModifyResponse（或失败时的 ErrorHandler）统一 Set，避免 ReverseProxy copyHeader 追加导致重复。
		proxy.ServeHTTP(w, r)
	})
}

func shouldRewriteModelPath(r *http.Request) bool {
	if r == nil || r.Method != http.MethodPost || r.Body == nil {
		return false
	}
	p := strings.TrimRight(r.URL.Path, "/")
	return p == "/v1/chat/completions" || p == "/v1/completions"
}

func rewriteRequestModel(r *http.Request, targetModel string) {
	origBody := r.Body
	buf, err := io.ReadAll(io.LimitReader(origBody, maxProxyRewriteBytes+1))
	if err != nil {
		r.Body = io.NopCloser(io.MultiReader(bytes.NewReader(buf), origBody))
		return
	}
	if len(buf) > maxProxyRewriteBytes {
		r.Body = io.NopCloser(io.MultiReader(bytes.NewReader(buf), origBody))
		return
	}
	_ = origBody.Close()

	resetBody := func(data []byte) {
		r.Body = io.NopCloser(bytes.NewReader(data))
		r.GetBody = func() (io.ReadCloser, error) {
			return io.NopCloser(bytes.NewReader(data)), nil
		}
		r.ContentLength = int64(len(data))
		r.Header.Set("Content-Length", strconv.Itoa(len(data)))
	}

	if len(bytes.TrimSpace(buf)) == 0 {
		resetBody(buf)
		return
	}
	var payload map[string]json.RawMessage
	if err := json.Unmarshal(buf, &payload); err != nil || payload == nil {
		resetBody(buf)
		return
	}
	encodedModel, err := json.Marshal(targetModel)
	if err != nil {
		resetBody(buf)
		return
	}
	payload["model"] = encodedModel
	rewritten, err := json.Marshal(payload)
	if err != nil {
		resetBody(buf)
		return
	}
	resetBody(rewritten)
}

func verifyBearerToken(header string, expected []byte) bool {
	if header == "" {
		return false
	}
	parts := strings.SplitN(header, " ", 2)
	if len(parts) != 2 || !strings.EqualFold(parts[0], "Bearer") || parts[1] == "" {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(parts[1]), expected) == 1
}

func setCORSHeaders(h http.Header) {
	h.Set("Access-Control-Allow-Origin", "*")
	h.Set("Access-Control-Allow-Headers", "Authorization, Content-Type")
	h.Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
}

func writeOpenAIError(w http.ResponseWriter, status int, message, errType, code string) {
	payload := struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Code    string `json:"code"`
		} `json:"error"`
	}{}
	payload.Error.Message = message
	payload.Error.Type = errType
	payload.Error.Code = code

	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}
