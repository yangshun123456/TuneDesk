package server

import (
	"bytes"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"mlx-workbench/internal/errorsx"
)

const (
	// MaxChatImageBytes 为单张聊天图片大小上限（10 MiB）。
	MaxChatImageBytes = 10 * 1024 * 1024
	// MaxImagesPerMessage 为单条消息允许附带的图片上限。
	MaxImagesPerMessage = 4
	// MaxHistoryReplayImages 为多轮对话中回放最近 1 轮含图消息的最大图片数。
	MaxHistoryReplayImages = 2
)

// ChatAttachment 描述持久化在 chat_messages.attachments_json 中的图片元数据。
type ChatAttachment struct {
	FileName  string `json:"file_name"`
	MimeType  string `json:"mime_type"`
	SizeBytes int64  `json:"size_bytes"`
}

// ValidatedImage 保存已通过扩展名、魔数与大小校验的原始图片数据。
type ValidatedImage struct {
	Ext      string
	MimeType string
	Data     []byte
}

var vlmModelTypes = map[string]bool{
	"qwen2_vl":               true,
	"qwen2_5_vl":             true,
	"qwen3_vl":               true,
	"llava":                  true,
	"llava_next":             true,
	"llava_onevision":        true,
	"gemma3":                 true,
	"gemma3n":                true,
	"internvl":               true,
	"minicpmv":               true,
	"pixtral":                true,
	"mllama":                 true,
	"paligemma":              true,
	"idefics":                true,
	"idefics2":               true,
	"idefics3":               true,
	"phi3_v":                 true,
	"phi4mm":                 true,
	"smolvlm":                true,
	"molmo":                  true,
	"florence2":              true,
	"janus":                  true,
	"deepseek_vl":            true,
	"vision_encoder_decoder": true,
	"aria":                   true,
	"aya_vision":             true,
	"mistral3":               true,
	"kimi_vl":                true,
}

var vlmArchTokens = []string{
	"vlfor",
	"vision2seq",
	"imagetexttotext",
	"llava",
	"mllama",
	"paligemma",
	"internvl",
	"pixtral",
	"idefics",
	"gemma3forconditionalgeneration",
	"qwen2vl",
	"qwen2_5_vl",
	"qwen3vl",
	"smolvlm",
	"minicpmv",
	"phi3v",
	"molmo",
	"florence2",
	"janus",
	"deepseekvl",
}

// DetectVLMModel 仅依据本地模型目录中的 config.json 判断是否为原生识图（VLM）模型。
func DetectVLMModel(modelDir string) bool {
	if strings.TrimSpace(modelDir) == "" {
		return false
	}
	cfgPath := filepath.Join(modelDir, "config.json")
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return false
	}
	var cfg struct {
		ModelType     string   `json:"model_type"`
		Architectures []string `json:"architectures"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return false
	}
	mt := strings.ToLower(strings.TrimSpace(cfg.ModelType))
	if vlmModelTypes[mt] || strings.HasSuffix(mt, "_vl") {
		return true
	}
	for _, arch := range cfg.Architectures {
		low := strings.ToLower(strings.TrimSpace(arch))
		for _, tok := range vlmArchTokens {
			if strings.Contains(low, tok) {
				return true
			}
		}
	}
	return false
}

// ValidateAndReadImage 校验图片扩展名、文件大小（<=10 MiB）与文件头魔数，支持 PNG / JPEG / WebP。
func ValidateAndReadImage(imagePath string) (ValidatedImage, error) {
	cleaned := strings.TrimSpace(imagePath)
	if cleaned == "" {
		return ValidatedImage{}, errorsx.New("invalid_image", "图片路径不能为空。", "empty image path")
	}
	ext := strings.ToLower(filepath.Ext(cleaned))
	switch ext {
	case ".png", ".jpg", ".jpeg", ".webp":
	default:
		return ValidatedImage{}, errorsx.New("invalid_image", "不支持的图片格式：仅支持 PNG / JPG / JPEG / WebP。", ext)
	}
	info, err := os.Stat(cleaned)
	if err != nil || !info.Mode().IsRegular() {
		return ValidatedImage{}, errorsx.New("invalid_image", "无法读取所选图片文件。", cleaned)
	}
	if info.Size() <= 0 {
		return ValidatedImage{}, errorsx.New("invalid_image", "图片文件为空。", cleaned)
	}
	if info.Size() > MaxChatImageBytes {
		return ValidatedImage{}, errorsx.New("invalid_image", "单张图片不能超过 10 MiB。", fmt.Sprintf("size=%d", info.Size()))
	}
	data, err := os.ReadFile(cleaned)
	if err != nil {
		return ValidatedImage{}, errorsx.New("invalid_image", "读取图片内容失败。", err.Error())
	}
	if len(data) > MaxChatImageBytes {
		return ValidatedImage{}, errorsx.New("invalid_image", "单张图片不能超过 10 MiB。", fmt.Sprintf("size=%d", len(data)))
	}

	mime, normExt, ok := sniffImageMagic(data)
	if !ok {
		return ValidatedImage{}, errorsx.New("invalid_image", "文件内容与图片格式不匹配（魔数校验失败），仅支持真实 PNG / JPEG / WebP 图片。", cleaned)
	}
	return ValidatedImage{
		Ext:      normExt,
		MimeType: mime,
		Data:     data,
	}, nil
}

func sniffImageMagic(data []byte) (mimeType, ext string, ok bool) {
	if len(data) >= 8 && bytes.Equal(data[:8], []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'}) {
		return "image/png", ".png", true
	}
	if len(data) >= 3 && data[0] == 0xff && data[1] == 0xd8 && data[2] == 0xff {
		return "image/jpeg", ".jpg", true
	}
	if len(data) >= 12 && bytes.Equal(data[:4], []byte("RIFF")) && bytes.Equal(data[8:12], []byte("WEBP")) {
		return "image/webp", ".webp", true
	}
	return "", "", false
}

// SetChatImagesDir 配置聊天图片持久化目录（如 artifacts/chat-images）。
func (s *Service) SetChatImagesDir(dir string) {
	s.mu.Lock()
	s.chatImagesDir = strings.TrimSpace(dir)
	s.mu.Unlock()
}

func (s *Service) persistChatImages(images []ValidatedImage) ([]ChatAttachment, error) {
	s.mu.RLock()
	dir := s.chatImagesDir
	s.mu.RUnlock()
	if strings.TrimSpace(dir) == "" {
		return nil, errorsx.New("config_error", "聊天图片存储目录未初始化。", "chatImagesDir empty")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("create chat images dir: %w", err)
	}

	var saved []ChatAttachment
	for _, img := range images {
		fileName := randomImageFileName(img.Ext)
		dst := filepath.Join(dir, fileName)
		if err := os.WriteFile(dst, img.Data, 0o600); err != nil {
			for _, prev := range saved {
				_ = os.Remove(filepath.Join(dir, prev.FileName))
			}
			return nil, fmt.Errorf("save chat image: %w", err)
		}
		saved = append(saved, ChatAttachment{
			FileName:  fileName,
			MimeType:  img.MimeType,
			SizeBytes: int64(len(img.Data)),
		})
	}
	return saved, nil
}

func (s *Service) removeChatImageFiles(fileNames []string) {
	s.mu.RLock()
	dir := s.chatImagesDir
	s.mu.RUnlock()
	if strings.TrimSpace(dir) == "" || len(fileNames) == 0 {
		return
	}
	for _, name := range fileNames {
		clean := strings.TrimSpace(name)
		if !isSafeChatImageFileName(clean) {
			continue
		}
		_ = os.Remove(filepath.Join(dir, clean))
	}
}

// ReadChatImageDataURL 严格校验文件名并从 ChatImagesDir 读取图片返回 base64 data URL。
func (s *Service) ReadChatImageDataURL(fileName string) (string, error) {
	clean := strings.TrimSpace(fileName)
	if !isSafeChatImageFileName(clean) {
		return "", errorsx.New("invalid_path", "非法的图片文件名（禁止路径穿越或子目录访问）。", fileName)
	}

	s.mu.RLock()
	dir := s.chatImagesDir
	s.mu.RUnlock()
	if strings.TrimSpace(dir) == "" {
		return "", errorsx.New("config_error", "聊天图片存储目录未初始化。", "chatImagesDir empty")
	}

	baseAbs, err := filepath.Abs(dir)
	if err != nil {
		return "", err
	}
	fullAbs, err := filepath.Abs(filepath.Join(baseAbs, clean))
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(baseAbs, fullAbs)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) || filepath.IsAbs(rel) {
		return "", errorsx.New("invalid_path", "拒绝访问超出聊天图片目录的文件路径。", fullAbs)
	}

	info, err := os.Lstat(fullAbs)
	if err != nil || !info.Mode().IsRegular() {
		return "", errorsx.New("not_found", "图片文件不存在或已清理。", clean)
	}
	if info.Size() > MaxChatImageBytes {
		return "", errorsx.New("invalid_image", "图片文件超过 10 MiB 上限。", fmt.Sprintf("size=%d", info.Size()))
	}
	if realBase, err := filepath.EvalSymlinks(baseAbs); err == nil {
		if realFull, err := filepath.EvalSymlinks(fullAbs); err == nil {
			realRel, rerr := filepath.Rel(realBase, realFull)
			if rerr != nil || realRel == "." || realRel == ".." || strings.HasPrefix(realRel, ".."+string(os.PathSeparator)) || filepath.IsAbs(realRel) {
				return "", errorsx.New("invalid_path", "拒绝通过符号链接越界读取聊天图片。", realFull)
			}
		}
	}

	data, err := os.ReadFile(fullAbs)
	if err != nil {
		return "", err
	}
	mime, _, ok := sniffImageMagic(data)
	if !ok {
		return "", errorsx.New("invalid_image", "图片文件内容异常或已损坏。", clean)
	}
	return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data), nil
}

func isSafeChatImageFileName(name string) bool {
	if name == "" || strings.Contains(name, "..") || strings.ContainsAny(name, `/\`) {
		return false
	}
	if filepath.Base(name) != name {
		return false
	}
	switch strings.ToLower(filepath.Ext(name)) {
	case ".png", ".jpg", ".jpeg", ".webp":
		return true
	default:
		return false
	}
}

func randomImageFileName(ext string) string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "img-" + hex.EncodeToString(b[:]) + ext
}

func buildMultimodalContent(text string, dataURLs []string) any {
	if len(dataURLs) == 0 {
		return text
	}
	parts := make([]map[string]any, 0, len(dataURLs)+1)
	if strings.TrimSpace(text) != "" {
		parts = append(parts, map[string]any{
			"type": "text",
			"text": text,
		})
	}
	for _, url := range dataURLs {
		parts = append(parts, map[string]any{
			"type":      "image_url",
			"image_url": map[string]any{"url": url},
		})
	}
	return parts
}
