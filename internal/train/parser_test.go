package train

import (
	"math"
	"testing"
)

func almostEqual(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func TestParseMetricLine(t *testing.T) {
	tests := []struct {
		name   string
		line   string
		wantOK bool
		want   MetricPoint
	}{
		{
			name:   "标准 Train loss 行（含完整字段与科学计数法 LR）",
			line:   "Iter 10: Train loss 2.134, Learning Rate 1.000e-05, It/sec 0.512, Tokens/sec 128.4, Trained Tokens 512, Peak mem 11.42 GB",
			wantOK: true,
			want: MetricPoint{
				Step:      10,
				Split:     "train",
				Loss:      2.134,
				LR:        1.0e-5,
				ItPerSec:  0.512,
				TokPerSec: 128.4,
				PeakMemGB: 11.42,
			},
		},
		{
			name:   "标准 Val loss 行",
			line:   "Iter 100: Val loss 1.842, Val took 3.210s",
			wantOK: true,
			want: MetricPoint{
				Step:  100,
				Split: "val",
				Loss:  1.842,
			},
		},
		{
			name:   "无 Peak mem 与 Tokens/sec 的 Train 行（科学计数法 LR 1.250e-05）",
			line:   "Iter 20: Train loss 1.950, Learning Rate 1.250e-05, It/sec 0.620, Trained Tokens 1024",
			wantOK: true,
			want: MetricPoint{
				Step:     20,
				Split:    "train",
				Loss:     1.950,
				LR:       1.25e-5,
				ItPerSec: 0.620,
			},
		},
		{
			name:   "小写字段与尾部回车换行 \\r\\n",
			line:   "iter 30: train loss 1.712, learning rate 5.0e-06, it/sec 0.800, tokens/sec 210.5, peak mem 9.10 gb\r\n",
			wantOK: true,
			want: MetricPoint{
				Step:      30,
				Split:     "train",
				Loss:      1.712,
				LR:        5.0e-6,
				ItPerSec:  0.800,
				TokPerSec: 210.5,
				PeakMemGB: 9.10,
			},
		},
		{
			name:   "含前置 tqdm 回车覆盖 \\r 与 Validation 拼写及 MB 内存单位",
			line:   "Calculating loss: 50%|\rIter 50: Validation loss 1.550, Peak mem 2048 MB\r",
			wantOK: true,
			want: MetricPoint{
				Step:      50,
				Split:     "val",
				Loss:      1.550,
				PeakMemGB: 2.0,
			},
		},
		{
			name:   "含 ANSI 颜色码与极简 Train 行",
			line:   "\x1b[32mIter 1: Train loss 3.200\x1b[0m\r",
			wantOK: true,
			want: MetricPoint{
				Step:  1,
				Split: "train",
				Loss:  3.200,
			},
		},
		{
			name:   "mlx_lm 0.32+ TrainUI 验证行（含 ANSI 256 色）",
			line:   "  \x1b[38;5;244m   1\x1b[0m    \x1b[1;35mval\x1b[0m \x1b[1m2.565\x1b[0m    \x1b[38;5;244m4.37s\x1b[0m",
			wantOK: true,
			want: MetricPoint{
				Step:  1,
				Split: "val",
				Loss:  2.565,
			},
		},
		{
			name:   "mlx_lm 0.32+ TrainUI 训练行（下降箭头与 ANSI）",
			line:   "  \x1b[38;5;244m  10\x1b[0m    \x1b[1;32m2.405 ▼\x1b[0m    \x1b[1m   26\x1b[0m    \x1b[38;5;244m 0.3k\x1b[0m",
			wantOK: true,
			want: MetricPoint{
				Step:      10,
				Split:     "train",
				Loss:      2.405,
				TokPerSec: 26,
			},
		},
		{
			name:   "mlx_lm 0.32+ TrainUI 训练行（上升箭头与千分位 tok/s）",
			line:   "  \x1b[38;5;244m  60\x1b[0m    \x1b[1;33m1.160 ▲\x1b[0m    \x1b[1m1,284\x1b[0m    \x1b[38;5;244m 2.0k\x1b[0m",
			wantOK: true,
			want: MetricPoint{
				Step:      60,
				Split:     "train",
				Loss:      1.160,
				TokPerSec: 1284,
			},
		},
		{
			name:   "mlx_lm 0.32+ TrainUI 表头行返回 false",
			line:   "  \x1b[1miter   train_loss     tok/s     tokens\x1b[0m",
			wantOK: false,
		},
		{
			name:   "mlx_lm 0.32+ TrainUI save 行返回 false",
			line:   "  \x1b[1;32msave\x1b[0m  \x1b[38;5;244m0000050_adapters.safetensors\x1b[0m",
			wantOK: false,
		},
		{
			name:   "纯文本日志返回 false",
			line:   "Loading pretrained model from /models/qwen2.5-7b-4bit",
			wantOK: false,
		},
		{
			name:   "仅含耗时不含 loss 的 Iter 行返回 false",
			line:   "Iter 100: Val took 3.210s",
			wantOK: false,
		},
		{
			name:   "空行返回 false",
			line:   "   \r\n",
			wantOK: false,
		},
		{
			name:   "非法 loss 文本返回 false",
			line:   "Iter 10: Train loss nan, Learning Rate 1.000e-05",
			wantOK: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := ParseMetricLine(tc.line)
			if ok != tc.wantOK {
				t.Fatalf("ParseMetricLine(%q) ok=%v, want %v (got=%+v)", tc.line, ok, tc.wantOK, got)
			}
			if !ok {
				return
			}
			if got.Step != tc.want.Step {
				t.Errorf("Step=%d, want %d", got.Step, tc.want.Step)
			}
			if got.Split != tc.want.Split {
				t.Errorf("Split=%q, want %q", got.Split, tc.want.Split)
			}
			if !almostEqual(got.Loss, tc.want.Loss, 1e-6) {
				t.Errorf("Loss=%v, want %v", got.Loss, tc.want.Loss)
			}
			if !almostEqual(got.LR, tc.want.LR, 1e-10) {
				t.Errorf("LR=%v, want %v", got.LR, tc.want.LR)
			}
			if !almostEqual(got.ItPerSec, tc.want.ItPerSec, 1e-6) {
				t.Errorf("ItPerSec=%v, want %v", got.ItPerSec, tc.want.ItPerSec)
			}
			if !almostEqual(got.TokPerSec, tc.want.TokPerSec, 1e-6) {
				t.Errorf("TokPerSec=%v, want %v", got.TokPerSec, tc.want.TokPerSec)
			}
			if !almostEqual(got.PeakMemGB, tc.want.PeakMemGB, 1e-4) {
				t.Errorf("PeakMemGB=%v, want %v", got.PeakMemGB, tc.want.PeakMemGB)
			}
		})
	}
}
