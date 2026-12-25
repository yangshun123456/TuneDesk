package train

import (
	"encoding/json"
	"math"
	"regexp"
	"strconv"
	"strings"
)

// TrainEvent 描述从 torch_train_helper.py stdout 解析得到的单条结构化 JSON 事件。
type TrainEvent struct {
	Event           string      `json:"event"` // "init" | "metric" | "saved" | "warning" | "done" | "error"
	Provider        string      `json:"provider,omitempty"`
	Device          string      `json:"device,omitempty"`
	DType           string      `json:"dtype,omitempty"`
	TrainableParams int64       `json:"trainable_params,omitempty"`
	Metric          MetricPoint `json:"metric,omitempty"`
	Step            int         `json:"step,omitempty"`
	Path            string      `json:"path,omitempty"`
	FinalStep       int         `json:"final_step,omitempty"`
	BestValLoss     float64     `json:"best_val_loss,omitempty"`
	Code            string      `json:"code,omitempty"`
	Message         string      `json:"message,omitempty"`
}

type rawJSONTrainEvent struct {
	Event           string   `json:"event"`
	Provider        string   `json:"provider"`
	Device          string   `json:"device"`
	DType           string   `json:"dtype"`
	TrainableParams int64    `json:"trainable_params"`
	Split           string   `json:"split"`
	Step            int      `json:"step"`
	Loss            *float64 `json:"loss"`
	LR              float64  `json:"lr"`
	ItPerSec        float64  `json:"it_per_sec"`
	TokPerSec       float64  `json:"tok_per_sec"`
	PeakMemGB       float64  `json:"peak_mem_gb"`
	Path            string   `json:"path"`
	FinalStep       int      `json:"final_step"`
	BestValLoss     float64  `json:"best_val_loss"`
	Code            string   `json:"code"`
	Message         string   `json:"message"`
}

// MetricPoint 描述从 mlx_lm.lora 输出解析得到的单个训练或验证指标点。
type MetricPoint struct {
	Step      int     `json:"step"`
	Split     string  `json:"split"` // "train" 或 "val"
	Loss      float64 `json:"loss"`
	LR        float64 `json:"lr"`
	ItPerSec  float64 `json:"it_per_sec"`
	TokPerSec float64 `json:"tok_per_sec"`
	PeakMemGB float64 `json:"peak_mem_gb"`
	TS        int64   `json:"ts,omitempty"`
}

const numPattern = `([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)`

var (
	reANSI       = regexp.MustCompile(`\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?]*[ -/]*[@-~]`)
	reHeader     = regexp.MustCompile(`(?i)\biter(?:ation)?\s+(\d+)\s*:\s*(train|val(?:idation)?)\s+loss\s*[:=]?\s*` + numPattern + `(?:$|\s|[,;)\]|])`)
	reTableTrain = regexp.MustCompile(`^\s*(\d+)\s+` + numPattern + `\s*(?:[▼▲])?\s+([\d,]+(?:\.\d+)?)\s+[\d,]+(?:\.\d+)?[kKmM]?\s*$`)
	reTableVal   = regexp.MustCompile(`(?i)^\s*(\d+)\s+val\s+` + numPattern + `\s+\d+(?:\.\d+)?s\s*$`)
	reLR         = regexp.MustCompile(`(?i)\b(?:learning\s+rate|lr)\s*[:=]?\s*` + numPattern + `(?:$|\s|[,;)\]|])`)
	reItPerSec   = regexp.MustCompile(`(?i)\bit(?:er)?\s*/\s*sec\s*[:=]?\s*` + numPattern + `(?:$|\s|[,;)\]|])`)
	reTokSec     = regexp.MustCompile(`(?i)\btok(?:ens?)?\s*/\s*sec\s*[:=]?\s*` + numPattern + `(?:$|\s|[,;)\]|])`)
	rePeakMem    = regexp.MustCompile(`(?i)\bpeak\s+mem(?:ory)?\s*[:=]?\s*` + numPattern + `\s*(gb|gib|mb|mib)?(?:$|\s|[,;)\]|])`)
)

// ParseMetricLine 解析单行 `mlx_lm.lora` 输出（兼容多版本字段、大小写、科学计数法、ANSI 码与 \r 回车覆盖）。
// 仅当成功提取 step 与有限数值 loss 时返回 (MetricPoint, true)；普通日志行返回 false。
func ParseMetricLine(line string) (MetricPoint, bool) {
	if line == "" {
		return MetricPoint{}, false
	}
	cleaned := reANSI.ReplaceAllString(line, "")
	cleaned = strings.ReplaceAll(cleaned, "\n", "")

	// 按 \r 分段自右向左扫描，兼容尾部 \r 与 tqdm 回车覆盖输出。
	segments := strings.Split(cleaned, "\r")
	for i := len(segments) - 1; i >= 0; i-- {
		seg := strings.TrimSpace(segments[i])
		if seg == "" {
			continue
		}
		if pt, ok := parseMetricSegment(seg); ok {
			return pt, true
		}
	}
	return MetricPoint{}, false
}

func parseMetricSegment(seg string) (MetricPoint, bool) {
	if pt, ok := parseLegacyMetricSegment(seg); ok {
		return pt, true
	}
	return parseTrainUITableSegment(seg)
}

func parseTrainUITableSegment(seg string) (MetricPoint, bool) {
	if m := reTableVal.FindStringSubmatch(seg); len(m) == 3 {
		step, err := strconv.Atoi(m[1])
		if err != nil {
			return MetricPoint{}, false
		}
		loss, err := strconv.ParseFloat(m[2], 64)
		if err != nil || math.IsNaN(loss) || math.IsInf(loss, 0) {
			return MetricPoint{}, false
		}
		return MetricPoint{
			Step:  step,
			Split: "val",
			Loss:  loss,
		}, true
	}
	if m := reTableTrain.FindStringSubmatch(seg); len(m) == 4 {
		step, err := strconv.Atoi(m[1])
		if err != nil {
			return MetricPoint{}, false
		}
		loss, err := strconv.ParseFloat(m[2], 64)
		if err != nil || math.IsNaN(loss) || math.IsInf(loss, 0) {
			return MetricPoint{}, false
		}
		tokStr := strings.ReplaceAll(m[3], ",", "")
		tokSec, _ := strconv.ParseFloat(tokStr, 64)
		if math.IsNaN(tokSec) || math.IsInf(tokSec, 0) {
			tokSec = 0
		}
		return MetricPoint{
			Step:      step,
			Split:     "train",
			Loss:      loss,
			TokPerSec: tokSec,
		}, true
	}
	return MetricPoint{}, false
}

func parseLegacyMetricSegment(seg string) (MetricPoint, bool) {
	m := reHeader.FindStringSubmatch(seg)
	if len(m) != 4 {
		return MetricPoint{}, false
	}
	step, err := strconv.Atoi(m[1])
	if err != nil {
		return MetricPoint{}, false
	}
	loss, err := strconv.ParseFloat(m[3], 64)
	if err != nil || math.IsNaN(loss) || math.IsInf(loss, 0) {
		return MetricPoint{}, false
	}

	split := "train"
	if strings.HasPrefix(strings.ToLower(m[2]), "val") {
		split = "val"
	}

	pt := MetricPoint{
		Step:  step,
		Split: split,
		Loss:  loss,
	}

	if v, ok := parseOptionalFloat(reLR, seg); ok {
		pt.LR = v
	}
	if v, ok := parseOptionalFloat(reItPerSec, seg); ok {
		pt.ItPerSec = v
	}
	if v, ok := parseOptionalFloat(reTokSec, seg); ok {
		pt.TokPerSec = v
	}
	if memMatch := rePeakMem.FindStringSubmatch(seg); len(memMatch) == 3 {
		if v, err := strconv.ParseFloat(memMatch[1], 64); err == nil && !math.IsNaN(v) && !math.IsInf(v, 0) {
			unit := strings.ToLower(memMatch[2])
			if unit == "mb" || unit == "mib" {
				v /= 1024.0
			}
			pt.PeakMemGB = v
		}
	}

	return pt, true
}

func parseOptionalFloat(re *regexp.Regexp, seg string) (float64, bool) {
	m := re.FindStringSubmatch(seg)
	if len(m) != 2 {
		return 0, false
	}
	v, err := strconv.ParseFloat(m[1], 64)
	if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, false
	}
	return v, true
}

// ParseJSONEventLine 解析单行 torch_train_helper.py 输出的结构化 JSON 事件。
// 兼容 init / metric / saved / warning / done / error；非 JSON、进度条、警告文本、截断或非法字段均安全返回 ok=false。
func ParseJSONEventLine(line string) (TrainEvent, bool) {
	if line == "" {
		return TrainEvent{}, false
	}
	trimmed := strings.TrimSpace(reANSI.ReplaceAllString(line, ""))
	if len(trimmed) < 2 || trimmed[0] != '{' || trimmed[len(trimmed)-1] != '}' {
		return TrainEvent{}, false
	}

	var raw rawJSONTrainEvent
	if err := json.Unmarshal([]byte(trimmed), &raw); err != nil {
		return TrainEvent{}, false
	}

	evName := strings.ToLower(strings.TrimSpace(raw.Event))
	switch evName {
	case "init":
		return TrainEvent{
			Event:           "init",
			Provider:        raw.Provider,
			Device:          raw.Device,
			DType:           raw.DType,
			TrainableParams: raw.TrainableParams,
		}, true
	case "metric":
		if raw.Loss == nil || !isFinite(*raw.Loss) || raw.Step < 0 {
			return TrainEvent{}, false
		}
		split := "train"
		if strings.HasPrefix(strings.ToLower(strings.TrimSpace(raw.Split)), "val") {
			split = "val"
		}
		pt := MetricPoint{
			Step:      raw.Step,
			Split:     split,
			Loss:      *raw.Loss,
			LR:        finiteOrZero(raw.LR),
			ItPerSec:  finiteOrZero(raw.ItPerSec),
			TokPerSec: finiteOrZero(raw.TokPerSec),
			PeakMemGB: finiteOrZero(raw.PeakMemGB),
		}
		return TrainEvent{
			Event:  "metric",
			Step:   raw.Step,
			Metric: pt,
		}, true
	case "saved":
		return TrainEvent{
			Event: "saved",
			Step:  raw.Step,
			Path:  raw.Path,
		}, true
	case "warning":
		return TrainEvent{
			Event:   "warning",
			Code:    raw.Code,
			Message: raw.Message,
		}, true
	case "done":
		return TrainEvent{
			Event:       "done",
			FinalStep:   raw.FinalStep,
			BestValLoss: finiteOrZero(raw.BestValLoss),
		}, true
	case "error":
		return TrainEvent{
			Event:   "error",
			Code:    raw.Code,
			Message: raw.Message,
		}, true
	default:
		return TrainEvent{}, false
	}
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func finiteOrZero(v float64) float64 {
	if !isFinite(v) {
		return 0
	}
	return v
}
