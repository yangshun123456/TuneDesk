package server

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"

	"mlx-workbench/internal/env"
	"mlx-workbench/internal/errorsx"
	"mlx-workbench/internal/task"
)

func TestServerStart_GGUFWithAdapterRejected(t *testing.T) {
	database := openTestDB(t)
	modelID := seedTestModel(t, database, filepath.Join(t.TempDir(), "base-model"), "org/base-model")
	adapterID := seedTestAdapter(t, database, "my-lora", modelID, t.TempDir(), "adapter_model.safetensors")

	svc := NewService(nil, database, task.NewManager(nil), nil)
	var processCalled bool
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
		processCalled = true
		return nil
	}

	err := svc.Start(context.Background(), ServerConfig{
		GGUFPath:  filepath.Join(t.TempDir(), "model.gguf"),
		AdapterID: adapterID,
		Host:      "127.0.0.1",
		Port:      pickFreePort(t),
	})
	if err == nil {
		t.Fatal("expected error when GGUFPath and AdapterID are both set")
	}
	want := "GGUF 格式暂不支持直接挂载 PEFT LoRA，请先融合后再导出 GGUF"
	if !strings.Contains(err.Error(), want) {
		t.Fatalf("error = %q, want substring %q", err.Error(), want)
	}
	if processCalled {
		t.Fatal("expected no backend process launched when GGUFPath + AdapterID rejected")
	}
}

func TestServerStart_GGUFAndModelIDMutuallyExclusive(t *testing.T) {
	database := openTestDB(t)
	modelID := seedTestModel(t, database, filepath.Join(t.TempDir(), "base-model"), "org/base-model")

	svc := NewService(nil, database, task.NewManager(nil), nil)
	var processCalled bool
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
		processCalled = true
		return nil
	}

	err := svc.Start(context.Background(), ServerConfig{
		ModelID:  modelID,
		GGUFPath: filepath.Join(t.TempDir(), "model.gguf"),
		Host:     "127.0.0.1",
		Port:     pickFreePort(t),
	})
	if err == nil {
		t.Fatal("expected error when both ModelID and GGUFPath are set")
	}
	if processCalled {
		t.Fatal("expected no backend process launched when ModelID + GGUFPath rejected")
	}
}

func TestServerStart_GGUFMissingLlamaServerErrorsWithoutFallback(t *testing.T) {
	database := openTestDB(t)
	tm := task.NewManager(nil)
	svc := NewService(nil, database, tm, nil)
	svc.backendFn = func() string { return "torch" }
	svc.detectEnvFn = func(ctx context.Context) (env.Status, error) {
		return env.Status{
			Backend:         "torch",
			Provider:        "cuda",
			LlamaServerPath: "",
		}, nil
	}
	var processCalled bool
	svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
		processCalled = true
		return nil
	}

	err := svc.Start(context.Background(), ServerConfig{
		GGUFPath: filepath.Join(t.TempDir(), "qwen-q4_k_m.gguf"),
		Host:     "127.0.0.1",
		Port:     pickFreePort(t),
	})
	if err == nil {
		t.Fatal("expected error when LlamaServerPath is empty for GGUF")
	}
	var appErr errorsx.AppError
	if !errors.As(err, &appErr) {
		t.Fatalf("expected errorsx.AppError, got %T: %v", err, err)
	}
	if appErr.Code != errorsx.CodeMissingLlamaCPP {
		t.Fatalf("appErr.Code = %q, want %q", appErr.Code, errorsx.CodeMissingLlamaCPP)
	}
	if !strings.Contains(appErr.UserMessage, "llama-server") {
		t.Fatalf("UserMessage = %q, want mention of llama-server", appErr.UserMessage)
	}
	if processCalled {
		t.Fatal("must not fall back to Python / torch_server_helper.py when llama-server is missing")
	}
	if tm.Active() != nil {
		t.Fatalf("expected heavy task lock released, got %+v", tm.Active())
	}
	if st := svc.GetStatus(); st.State != StateFailed || st.Running {
		t.Fatalf("expected StateFailed, got %+v", st)
	}
}

func TestServerStart_GGUFLaunchesLlamaServerArgs(t *testing.T) {
	cases := []struct {
		name      string
		gpuLayers int
		wantNGL   string
	}{
		{name: "default_auto_all", gpuLayers: 0, wantNGL: "-1"},
		{name: "explicit_positive", gpuLayers: 28, wantNGL: "28"},
		{name: "negative_clamped_to_auto", gpuLayers: -5, wantNGL: "-1"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			database := openTestDB(t)
			tm := task.NewManager(nil)
			svc := NewService(nil, database, tm, nil)
			llamaPath := filepath.Join(t.TempDir(), "llama-server.exe")
			ggufPath := filepath.Join(t.TempDir(), "qwen2.5-7b-q4_k_m.gguf")

			svc.backendFn = func() string { return "torch" }
			svc.detectEnvFn = func(ctx context.Context) (env.Status, error) {
				return env.Status{
					Backend:         "torch",
					Provider:        "cuda",
					LlamaServerPath: llamaPath,
				}, nil
			}
			svc.pollReadyFn = func(ctx context.Context, baseURL string) error {
				return nil
			}

			var (
				mu      sync.Mutex
				gotSpec task.ProcessSpec
			)
			svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
				mu.Lock()
				gotSpec = spec
				mu.Unlock()
				<-ctx.Done()
				return ctx.Err()
			}

			port := pickFreePort(t)
			err := svc.Start(context.Background(), ServerConfig{
				GGUFPath:  ggufPath,
				GPULayers: tc.gpuLayers,
				Host:      "127.0.0.1",
				Port:      port,
			})
			if err != nil {
				t.Fatalf("Start() error = %v", err)
			}
			defer func() { _ = svc.Stop() }()

			if st := svc.GetStatus(); !st.Running || st.ModelLabel != filepath.Base(ggufPath) {
				t.Fatalf("unexpected running status: %+v", st)
			}

			mu.Lock()
			spec := gotSpec
			mu.Unlock()

			if spec.Cmd != llamaPath {
				t.Fatalf("Cmd = %q, want %q", spec.Cmd, llamaPath)
			}
			if len(spec.Args) != 8 {
				t.Fatalf("Args = %#v, want 8 elements", spec.Args)
			}
			portVal, convErr := strconv.Atoi(spec.Args[3])
			if convErr != nil || portVal <= 0 || portVal == port {
				t.Fatalf("internal port arg = %q (err=%v), want free local port != %d", spec.Args[3], convErr, port)
			}
			wantArgs := []string{
				"--host", "127.0.0.1",
				"--port", spec.Args[3],
				"-m", ggufPath,
				"-ngl", tc.wantNGL,
			}
			if !reflect.DeepEqual(spec.Args, wantArgs) {
				t.Fatalf("Args = %#v, want %#v", spec.Args, wantArgs)
			}
		})
	}
}

func TestServerStart_TorchModelLaunchesTorchServerHelper(t *testing.T) {
	scriptsDir := t.TempDir()
	scriptPath := filepath.Join(scriptsDir, "torch_server_helper.py")
	if err := os.WriteFile(scriptPath, []byte("# stub\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	fakeVenvDir := filepath.Join(t.TempDir(), "torch-venv")
	fakePython := env.VenvPythonPathForOS(runtime.GOOS, fakeVenvDir)
	if err := os.MkdirAll(filepath.Dir(fakePython), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(fakePython, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	modelDir := filepath.Join(t.TempDir(), "Qwen2.5-7B-Instruct")
	adapterDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(adapterDir, "adapter_config.json"), []byte(`{"r":16}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(adapterDir, "adapter_model.safetensors"), []byte("weights"), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("with_adapter_and_gpu_index", func(t *testing.T) {
		database := openTestDB(t)
		modelID := seedTestModel(t, database, modelDir, "Qwen/Qwen2.5-7B-Instruct")
		adapterID := seedTestAdapter(t, database, "lora-1", modelID, adapterDir, "adapter_model.safetensors")

		svc := NewService(nil, database, task.NewManager(nil), nil)
		svc.SetScriptsDir(scriptsDir)
		svc.backendFn = func() string { return "torch" }
		svc.runtimePythonFn = func() string { return fakePython }
		svc.detectEnvFn = func(ctx context.Context) (env.Status, error) {
			return env.Status{
				Backend:     "torch",
				Provider:    "cuda",
				SelectedGPU: &env.GPUInfo{Index: 1, Name: "RTX 4090"},
			}, nil
		}
		svc.pollReadyFn = func(ctx context.Context, baseURL string) error { return nil }

		var (
			mu      sync.Mutex
			gotSpec task.ProcessSpec
			sawFile bool
		)
		svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
			mu.Lock()
			gotSpec = spec
			for i := 0; i < len(spec.Args)-1; i++ {
				if spec.Args[i] == "--adapter-path" {
					if _, err := os.Stat(filepath.Join(spec.Args[i+1], "adapter_model.safetensors")); err == nil {
						sawFile = true
					}
				}
			}
			mu.Unlock()
			<-ctx.Done()
			return ctx.Err()
		}

		port := pickFreePort(t)
		if err := svc.Start(context.Background(), ServerConfig{
			ModelID:   modelID,
			AdapterID: adapterID,
			Host:      "127.0.0.1",
			Port:      port,
		}); err != nil {
			t.Fatalf("Start() error = %v", err)
		}
		defer func() { _ = svc.Stop() }()

		mu.Lock()
		spec := gotSpec
		stagedOK := sawFile
		mu.Unlock()

		if spec.Cmd != fakePython {
			t.Fatalf("Cmd = %q, want %q", spec.Cmd, fakePython)
		}
		if !stagedOK {
			t.Fatalf("expected staged PEFT adapter directory with adapter_model.safetensors, args=%#v", spec.Args)
		}
		assertFlagValue(t, spec.Args, "--model", modelDir)
		assertFlagValue(t, spec.Args, "--host", "127.0.0.1")
		assertFlagValue(t, spec.Args, "--provider", "cuda")
		assertFlagValue(t, spec.Args, "--gpu-index", "1")
		if len(spec.Args) == 0 || spec.Args[0] != scriptPath {
			t.Fatalf("first arg = %v, want script %q", spec.Args, scriptPath)
		}
	})

	t.Run("without_adapter_and_no_gpu", func(t *testing.T) {
		database := openTestDB(t)
		modelID := seedTestModel(t, database, modelDir, "Qwen/Qwen2.5-7B-Instruct")

		svc := NewService(nil, database, task.NewManager(nil), nil)
		svc.SetScriptsDir(scriptsDir)
		svc.backendFn = func() string { return "torch" }
		svc.runtimePythonFn = func() string { return fakePython }
		svc.detectEnvFn = func(ctx context.Context) (env.Status, error) {
			return env.Status{
				Backend:     "torch",
				Provider:    "cpu",
				SelectedGPU: nil,
			}, nil
		}
		svc.pollReadyFn = func(ctx context.Context, baseURL string) error { return nil }

		var (
			mu      sync.Mutex
			gotSpec task.ProcessSpec
		)
		svc.runProcessFn = func(ctx context.Context, spec task.ProcessSpec, onLine func(string, string)) error {
			mu.Lock()
			gotSpec = spec
			mu.Unlock()
			<-ctx.Done()
			return ctx.Err()
		}

		if err := svc.Start(context.Background(), ServerConfig{
			ModelID: modelID,
			Host:    "127.0.0.1",
			Port:    pickFreePort(t),
		}); err != nil {
			t.Fatalf("Start() error = %v", err)
		}
		defer func() { _ = svc.Stop() }()

		mu.Lock()
		spec := gotSpec
		mu.Unlock()

		assertFlagValue(t, spec.Args, "--model", modelDir)
		assertFlagValue(t, spec.Args, "--host", "127.0.0.1")
		assertFlagValue(t, spec.Args, "--provider", "cpu")
		for _, a := range spec.Args {
			if a == "--adapter-path" || a == "--gpu-index" {
				t.Fatalf("unexpected optional flag %q in args %#v", a, spec.Args)
			}
		}
	})
}

func assertFlagValue(t *testing.T, args []string, flag, want string) {
	t.Helper()
	for i := 0; i < len(args)-1; i++ {
		if args[i] == flag {
			if args[i+1] != want {
				t.Fatalf("flag %s = %q, want %q (args=%#v)", flag, args[i+1], want, args)
			}
			return
		}
	}
	t.Fatalf("missing flag %s in args %#v", flag, args)
}
