package train

import (
	"math"
	"regexp"
	"strconv"
	"strings"
)

// MetricPoint 描述从 mlx_lm.lora 输出解析得到的单个训练或验证指标点。
type MetricPoint struct {
	Step      int     `json:"step"`
	Split     string  `json:"split"` // "train" 或 "val"
	Loss      float64 `json:"loss"`
	LR        float64 `json:"lr"`
	ItPerSec  float64 `json:"it_per_sec"`
	TokPerSec float64 `json:"tok_per_sec"`
	PeakMemGB float64 `json:"peak_mem_gb"`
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
