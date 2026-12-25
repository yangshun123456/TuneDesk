package config

import (
	"errors"
	"os"
	"testing"
)

func TestPathsForPlatformWindows(t *testing.T) {
	p := PathsForPlatform("windows", `C:\Users\demo`, `C:\Users\demo\AppData\Local`, "")

	wantSupport := `C:\Users\demo\AppData\Local\MLXWorkbench`
	if p.AppSupportDir != wantSupport {
		t.Fatalf("AppSupportDir = %q, want %q", p.AppSupportDir, wantSupport)
	}
	if p.DBPath != wantSupport+`\app.db` {
		t.Fatalf("DBPath = %q, unexpected", p.DBPath)
	}
	if p.SettingsPath != wantSupport+`\settings.json` {
		t.Fatalf("SettingsPath = %q, unexpected", p.SettingsPath)
	}
	if p.ScriptsDir != wantSupport+`\scripts` {
		t.Fatalf("ScriptsDir = %q, unexpected", p.ScriptsDir)
	}
	if p.RuntimeDir != wantSupport+`\runtime` {
		t.Fatalf("RuntimeDir = %q, unexpected", p.RuntimeDir)
	}
	if p.MLXVenvDir != wantSupport+`\runtime\mlx-venv` {
		t.Fatalf("MLXVenvDir = %q, unexpected", p.MLXVenvDir)
	}
	if p.GGUFVenvDir != wantSupport+`\runtime\gguf-venv` {
		t.Fatalf("GGUFVenvDir = %q, unexpected", p.GGUFVenvDir)
	}
	if p.KBVenvDir != wantSupport+`\runtime\kb-venv` {
		t.Fatalf("KBVenvDir = %q, unexpected", p.KBVenvDir)
	}
	if p.KBModelsDir != wantSupport+`\runtime\kb-models` {
		t.Fatalf("KBModelsDir = %q, unexpected", p.KBModelsDir)
	}
	if p.TorchVenvDir != wantSupport+`\runtime\torch-venv` {
		t.Fatalf("TorchVenvDir = %q, want %q", p.TorchVenvDir, wantSupport+`\runtime\torch-venv`)
	}
	if p.GGUFToolsDir != wantSupport+`\runtime\gguf-tools` {
		t.Fatalf("GGUFToolsDir = %q, want %q", p.GGUFToolsDir, wantSupport+`\runtime\gguf-tools`)
	}
	if p.ASRVenvDir != wantSupport+`\runtime\asr-venv` {
		t.Fatalf("ASRVenvDir = %q", p.ASRVenvDir)
	}
	if p.ASRModelsDir != wantSupport+`\runtime\asr-models` {
		t.Fatalf("ASRModelsDir = %q", p.ASRModelsDir)
	}
	if p.TTSVenvDir != wantSupport+`\runtime\tts-venv` {
		t.Fatalf("TTSVenvDir = %q", p.TTSVenvDir)
	}
	if p.TTSModelsDir != wantSupport+`\runtime\tts-models` {
		t.Fatalf("TTSModelsDir = %q", p.TTSModelsDir)
	}
	if p.TTSOutputsDir != wantSupport+`\artifacts\tts` {
		t.Fatalf("TTSOutputsDir = %q", p.TTSOutputsDir)
	}
	if p.VLMVenvDir != wantSupport+`\runtime\vlm-venv` {
		t.Fatalf("VLMVenvDir = %q", p.VLMVenvDir)
	}
	if p.MLXAudioVenvDir != wantSupport+`\runtime\mlx-audio-venv` {
		t.Fatalf("MLXAudioVenvDir = %q", p.MLXAudioVenvDir)
	}
	if p.QwenAudioVenvDir != wantSupport+`\runtime\qwen-audio-venv` {
		t.Fatalf("QwenAudioVenvDir = %q", p.QwenAudioVenvDir)
	}
	if p.ChatImagesDir != wantSupport+`\artifacts\chat-images` {
		t.Fatalf("ChatImagesDir = %q", p.ChatImagesDir)
	}
	if p.DefaultArtifactsDir != wantSupport+`\artifacts` {
		t.Fatalf("DefaultArtifactsDir = %q, unexpected", p.DefaultArtifactsDir)
	}
	wantDefaultHF := `C:\Users\demo\.cache\huggingface\hub`
	if p.DefaultHFCacheDir != wantDefaultHF {
		t.Fatalf("DefaultHFCacheDir = %q, want %q", p.DefaultHFCacheDir, wantDefaultHF)
	}

	// localAppData 为空时回退至 %USERPROFILE%\AppData\Local
	pFallback := PathsForPlatform("windows", `C:\Users\demo`, "", "")
	if pFallback.AppSupportDir != wantSupport {
		t.Fatalf("fallback AppSupportDir = %q, want %q", pFallback.AppSupportDir, wantSupport)
	}

	// 非空 hfHome 时使用 <hfHome>\hub
	pCustomHF := PathsForPlatform("windows", `C:\Users\demo`, `C:\Users\demo\AppData\Local`, `D:\hf-cache`)
	if pCustomHF.DefaultHFCacheDir != `D:\hf-cache\hub` {
		t.Fatalf("custom DefaultHFCacheDir = %q, want %q", pCustomHF.DefaultHFCacheDir, `D:\hf-cache\hub`)
	}
	pMixedHF := PathsForPlatform("windows", `C:\Users\demo`, `C:\Users\demo\AppData\Local`, `D:/hf-cache/`)
	if pMixedHF.DefaultHFCacheDir != `D:\hf-cache\hub` {
		t.Fatalf("mixed slash DefaultHFCacheDir = %q, want %q", pMixedHF.DefaultHFCacheDir, `D:\hf-cache\hub`)
	}
}

func TestPathsForPlatformDarwin(t *testing.T) {
	p := PathsForPlatform("darwin", "/Users/demo", "", "")

	wantSupport := "/Users/demo/Library/Application Support/MLXWorkbench"
	if p.AppSupportDir != wantSupport {
		t.Fatalf("AppSupportDir = %q, want %q", p.AppSupportDir, wantSupport)
	}
	if p.TorchVenvDir != wantSupport+"/runtime/torch-venv" {
		t.Fatalf("TorchVenvDir = %q, want %q", p.TorchVenvDir, wantSupport+"/runtime/torch-venv")
	}
	if p.GGUFToolsDir != wantSupport+"/runtime/gguf-tools" {
		t.Fatalf("GGUFToolsDir = %q, want %q", p.GGUFToolsDir, wantSupport+"/runtime/gguf-tools")
	}
	if p.MLXAudioVenvDir != wantSupport+"/runtime/mlx-audio-venv" {
		t.Fatalf("MLXAudioVenvDir = %q", p.MLXAudioVenvDir)
	}
	if p.QwenAudioVenvDir != wantSupport+"/runtime/qwen-audio-venv" {
		t.Fatalf("QwenAudioVenvDir = %q", p.QwenAudioVenvDir)
	}
	if p.DefaultHFCacheDir != "/Users/demo/.cache/huggingface/hub" {
		t.Fatalf("DefaultHFCacheDir = %q, unexpected", p.DefaultHFCacheDir)
	}

	pCustomHF := PathsForPlatform("darwin", "/Users/demo", "", "/Volumes/data/hf")
	if pCustomHF.DefaultHFCacheDir != "/Volumes/data/hf/hub" {
		t.Fatalf("custom DefaultHFCacheDir = %q, want /Volumes/data/hf/hub", pCustomHF.DefaultHFCacheDir)
	}

	// EnsureDirs 不应提前创建 torch-venv / gguf-tools
	tmpHome := t.TempDir()
	tp := PathsForHome(tmpHome)
	if err := EnsureDirs(tp); err != nil {
		t.Fatalf("EnsureDirs failed: %v", err)
	}
	for _, dir := range []string{tp.TorchVenvDir, tp.GGUFToolsDir, tp.ASRVenvDir, tp.TTSVenvDir, tp.VLMVenvDir, tp.MLXAudioVenvDir, tp.QwenAudioVenvDir} {
		if _, err := os.Stat(dir); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected dir %q not to be pre-created, err=%v", dir, err)
		}
	}
}

func TestIsProtectedPathWindowsCaseInsensitive(t *testing.T) {
	p := PathsForPlatform("windows", `C:\Users\demo`, `C:\Users\demo\AppData\Local`, "")

	protectedCases := []string{
		`c:\`,
		`C:\Windows`,
		`c:\program files`,
		`c:\users\demo`,
		`C:\Users\demo\AppData\Local`,
		p.AppSupportDir,
		`\\?\C:\`,
		`\\.\C:\`,
		`\\?\C:\Windows`,
		`\\?\c:\users\demo`,
		`\\`,
		`\\server`,
		`\\server\share`,
		`\\server\share\`,
		`\\?\UNC\server\share`,
		`\\.\unc\server\share\`,
	}
	for _, target := range protectedCases {
		if !IsProtectedPathForOS("windows", target, p.AppSupportDir, p.DefaultArtifactsDir) {
			t.Errorf("IsProtectedPathForOS(windows, %q) = false, want true", target)
		}
	}

	allowedCases := []string{
		`C:\Users\demo\models\qwen`,
		`\\?\C:\Users\demo\models\qwen`,
		`\\server\share\models\qwen`,
		`\\?\UNC\server\share\models\qwen`,
	}
	for _, allowed := range allowedCases {
		if IsProtectedPathForOS("windows", allowed, p.AppSupportDir, p.DefaultArtifactsDir) {
			t.Errorf("IsProtectedPathForOS(windows, %q) = true, want false", allowed)
		}
	}
}

func TestIsSameOrAncestorWindows(t *testing.T) {
	cases := []struct {
		candidate string
		target    string
		want      bool
	}{
		{`C:\Users\Demo`, `c:\users\demo\app`, true},
		{`C:\a`, `C:\ab`, false},
		{`c:\`, `C:\Windows`, true},
		{`c:\`, `D:\Windows`, false},
		{`C:\Users\demo\`, `c:/users/demo/sub`, true},
		{`C:\Users\demo\..\demo`, `C:\Users\demo\app`, true},
		{`\\server\share`, `\\SERVER\SHARE\dir`, true},
		{`\\server\share`, `\\server\share2\dir`, false},
		{`\\?\C:\Users\Demo`, `c:\users\demo\app`, true},
		{`C:\Users\Demo`, `\\?\c:\users\demo\app`, true},
		{`\\.\C:\`, `C:\Windows`, true},
		{`\\?\UNC\server\share`, `\\SERVER\SHARE\dir`, true},
		{`\\.\unc\server\share\dir`, `\\server\share\dir\sub`, true},
		{`\\?\UNC\server\share`, `\\server\share2\dir`, false},
	}
	for _, tc := range cases {
		if got := IsSameOrAncestorForOS("windows", tc.candidate, tc.target); got != tc.want {
			t.Errorf("IsSameOrAncestorForOS(windows, %q, %q) = %v, want %v", tc.candidate, tc.target, got, tc.want)
		}
	}
}
