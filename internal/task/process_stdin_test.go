package task

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestHelperStdinProcess(t *testing.T) {
	mode := os.Getenv("TASK_STDIN_HELPER_MODE")
	if mode == "" {
		return
	}
	switch mode {
	case "echo":
		scanner := bufio.NewScanner(os.Stdin)
		for scanner.Scan() {
			fmt.Println("ECHO:" + scanner.Text())
		}
		os.Exit(0)
	case "exit_immediately":
		os.Exit(0)
	case "block_stdin":
		_, _ = io.Copy(io.Discard, os.Stdin)
		os.Exit(0)
	default:
		fmt.Fprintf(os.Stderr, "unknown helper mode: %s\n", mode)
		os.Exit(2)
	}
}

func helperStdinEnv(mode string) []string {
	return append(os.Environ(), "TASK_STDIN_HELPER_MODE="+mode)
}

func TestRunProcessOnStdinEchoAndEOF(t *testing.T) {
	var mu sync.Mutex
	var out []string
	err := RunProcess(context.Background(), ProcessSpec{
		Cmd:  os.Args[0],
		Args: []string{"-test.run=^TestHelperStdinProcess$"},
		Env:  helperStdinEnv("echo"),
		OnStdin: func(stdin io.WriteCloser) {
			go func() {
				_, _ = io.WriteString(stdin, "hello-stream\n")
				_ = stdin.Close()
			}()
		},
	}, func(stream, line string) {
		if stream == "stdout" {
			mu.Lock()
			out = append(out, line)
			mu.Unlock()
		}
	})
	if err != nil {
		t.Fatalf("RunProcess failed: %v", err)
	}
	joined := strings.Join(out, "\n")
	if !strings.Contains(joined, "ECHO:hello-stream") {
		t.Fatalf("expected echoed line, got %q", joined)
	}
}

func TestRunProcessOnStdinStartFailureSkipsCallback(t *testing.T) {
	called := false
	missingCmd := filepath.Join(t.TempDir(), "does-not-exist-bin")
	err := RunProcess(context.Background(), ProcessSpec{
		Cmd: missingCmd,
		OnStdin: func(stdin io.WriteCloser) {
			called = true
			_ = stdin.Close()
		},
	}, nil)
	if err == nil {
		t.Fatal("expected start failure error")
	}
	if called {
		t.Fatal("OnStdin must not be called when cmd.Start fails")
	}
}

func TestRunProcessOnStdinChildExitDoesNotDeadlock(t *testing.T) {
	stdinCh := make(chan io.WriteCloser, 1)
	doneCh := make(chan error, 1)
	go func() {
		doneCh <- RunProcess(context.Background(), ProcessSpec{
			Cmd:  os.Args[0],
			Args: []string{"-test.run=^TestHelperStdinProcess$"},
			Env:  helperStdinEnv("exit_immediately"),
			OnStdin: func(stdin io.WriteCloser) {
				stdinCh <- stdin
			},
		}, nil)
	}()

	var stdinW io.WriteCloser
	select {
	case stdinW = <-stdinCh:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for OnStdin")
	}
	defer stdinW.Close()

	// 故意不关闭 stdinW，验证父进程已关 stdinR 且 cmd.Wait() 不会死锁。
	select {
	case err := <-doneCh:
		if err != nil {
			t.Fatalf("expected nil exit error, got %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("RunProcess deadlocked after child exited with stdinW still open")
	}

	if _, werr := io.WriteString(stdinW, "after-exit\n"); werr == nil {
		t.Fatal("expected broken pipe write error after child exited")
	}
}

func TestRunProcessOnStdinCancelTerminates(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	stdinCh := make(chan io.WriteCloser, 1)
	doneCh := make(chan error, 1)
	go func() {
		doneCh <- RunProcess(ctx, ProcessSpec{
			Cmd:  os.Args[0],
			Args: []string{"-test.run=^TestHelperStdinProcess$"},
			Env:  helperStdinEnv("block_stdin"),
			OnStdin: func(stdin io.WriteCloser) {
				stdinCh <- stdin
			},
		}, nil)
	}()

	var stdinW io.WriteCloser
	select {
	case stdinW = <-stdinCh:
	case <-time.After(2 * time.Second):
		cancel()
		t.Fatal("timed out waiting for OnStdin")
	}
	defer stdinW.Close()

	cancel()
	select {
	case err := <-doneCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("RunProcess did not exit promptly after context cancel")
	}
}
