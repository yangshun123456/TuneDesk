//go:build !windows

package task

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

func TestRunProcess_CancelKillsProcessGroup(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	childPIDCh := make(chan int, 1)
	var mu sync.Mutex
	var lines []string

	errCh := make(chan error, 1)
	go func() {
		errCh <- RunProcess(ctx, ProcessSpec{
			Cmd:  "/bin/sh",
			Args: []string{"-c", "sleep 30 & echo CHILD_PID=$!; wait"},
		}, func(stream, line string) {
			mu.Lock()
			lines = append(lines, line)
			mu.Unlock()
			if strings.HasPrefix(line, "CHILD_PID=") {
				pid, err := strconv.Atoi(strings.TrimPrefix(line, "CHILD_PID="))
				if err == nil {
					select {
					case childPIDCh <- pid:
					default:
					}
				}
			}
		})
	}()

	var childPID int
	select {
	case childPID = <-childPIDCh:
	case <-time.After(3 * time.Second):
		cancel()
		t.Fatal("timed out waiting for CHILD_PID")
	}

	// 确认子进程启动成功
	if err := syscall.Kill(childPID, 0); err != nil {
		cancel()
		t.Fatalf("expected child process %d to be running before cancel, got %v", childPID, err)
	}

	cancelStart := time.Now()
	cancel()

	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("RunProcess did not terminate within 10s after cancel")
	}
	if elapsed := time.Since(cancelStart); elapsed > 8*time.Second {
		t.Fatalf("expected cancellation to finish well before 8s, took %v", elapsed)
	}

	// 验证整个进程组已无残留子睡眠进程
	if err := waitProcessGone(childPID, 2*time.Second); err != nil {
		_ = syscall.Kill(childPID, syscall.SIGKILL)
		t.Fatalf("child process %d still alive after RunProcess returned: %v", childPID, err)
	}
}

func TestRunProcess_CancelEscalatesToSIGKILL(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	readyCh := make(chan int, 1)
	errCh := make(chan error, 1)
	go func() {
		errCh <- RunProcess(ctx, ProcessSpec{
			Cmd:  "/bin/sh",
			Args: []string{"-c", "trap '' INT TERM; echo READY_PID=$$; while true; do sleep 1; done"},
		}, func(stream, line string) {
			if strings.HasPrefix(line, "READY_PID=") {
				if pid, err := strconv.Atoi(strings.TrimPrefix(line, "READY_PID=")); err == nil {
					select {
					case readyCh <- pid:
					default:
					}
				}
			}
		})
	}()

	var pid int
	select {
	case pid = <-readyCh:
	case <-time.After(3 * time.Second):
		cancel()
		t.Fatal("timed out waiting for READY_PID")
	}

	cancelStart := time.Now()
	cancel()

	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
	case <-time.After(10 * time.Second):
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		t.Fatal("RunProcess failed to escalate to SIGKILL within 10s")
	}
	if elapsed := time.Since(cancelStart); elapsed < 4*time.Second {
		t.Fatalf("expected SIGINT (2s) + SIGTERM (3s) grace before SIGKILL, exited too quickly in %v", elapsed)
	}
	if err := waitProcessGone(pid, 2*time.Second); err != nil {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		t.Fatalf("process %d still alive after SIGKILL escalation: %v", pid, err)
	}
}

func TestRunProcess_SplitsCRAndCRLFWithoutDuplicates(t *testing.T) {
	var mu sync.Mutex
	var got []string
	err := RunProcess(context.Background(), ProcessSpec{
		Cmd:  "/bin/sh",
		Args: []string{"-c", `printf 'progress 10%%\rprogress 50%%\r\ndone\nlast'`},
	}, func(stream, line string) {
		if stream != "stdout" {
			return
		}
		mu.Lock()
		got = append(got, line)
		mu.Unlock()
	})
	if err != nil {
		t.Fatalf("RunProcess failed: %v", err)
	}

	want := []string{"progress 10%", "progress 50%", "done", "last"}
	if len(got) != len(want) {
		t.Fatalf("line count mismatch: got=%q want=%q", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("line %d mismatch: got=%q want=%q (all=%q)", i, got[i], want[i], got)
		}
	}
}

func TestRunProcess_LongLineUpTo1MB(t *testing.T) {
	longLine := strings.Repeat("a", 200*1024)
	var received string
	err := RunProcess(context.Background(), ProcessSpec{
		Cmd:  "/bin/sh",
		Args: []string{"-c", `printf '%s\n' "$0"`, longLine},
	}, func(stream, line string) {
		if stream == "stdout" {
			received = line
		}
	})
	if err != nil {
		t.Fatalf("RunProcess failed on long line: %v", err)
	}
	if len(received) != len(longLine) {
		t.Fatalf("expected long line length %d, got %d", len(longLine), len(received))
	}
}

func TestRunProcess_CleanSIGINTExitsPromptly(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	readyCh := make(chan struct{}, 1)
	errCh := make(chan error, 1)
	go func() {
		errCh <- RunProcess(ctx, ProcessSpec{
			Cmd:  "/bin/sh",
			Args: []string{"-c", "echo READY; exec sleep 30"},
		}, func(stream, line string) {
			if line == "READY" {
				select {
				case readyCh <- struct{}{}:
				default:
				}
			}
		})
	}()

	select {
	case <-readyCh:
	case <-time.After(3 * time.Second):
		cancel()
		t.Fatal("timed out waiting for READY")
	}

	cancelStart := time.Now()
	cancel()

	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("RunProcess did not exit promptly on clean SIGINT")
	}
	if elapsed := time.Since(cancelStart); elapsed >= time.Second {
		t.Fatalf("expected clean SIGINT exit well under 2s, took %v", elapsed)
	}
}

func TestRunProcess_CancelKillsIgnoredSIGINTChildWithClosedStdio(t *testing.T) {
	pidFile := filepath.Join(t.TempDir(), "child.pid")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	readyCh := make(chan struct{}, 1)
	errCh := make(chan error, 1)
	go func() {
		errCh <- RunProcess(ctx, ProcessSpec{
			Cmd:  "/bin/sh",
			Args: []string{"-c", `(trap '' INT; exec sleep 30) >/dev/null 2>&1 & echo $! > "$0"; echo READY; exec sleep 30`, pidFile},
		}, func(stream, line string) {
			if line == "READY" {
				select {
				case readyCh <- struct{}{}:
				default:
				}
			}
		})
	}()

	select {
	case <-readyCh:
	case <-time.After(3 * time.Second):
		cancel()
		t.Fatal("timed out waiting for READY")
	}

	rawPID, err := os.ReadFile(pidFile)
	if err != nil {
		cancel()
		t.Fatalf("failed to read child pid file: %v", err)
	}
	childPID, err := strconv.Atoi(strings.TrimSpace(string(rawPID)))
	if err != nil {
		cancel()
		t.Fatalf("invalid child pid %q: %v", string(rawPID), err)
	}
	t.Cleanup(func() {
		_ = syscall.Kill(childPID, syscall.SIGKILL)
	})
	if err := syscall.Kill(childPID, 0); err != nil {
		cancel()
		t.Fatalf("expected child process %d to be alive before cancel, got %v", childPID, err)
	}

	cancelStart := time.Now()
	cancel()

	select {
	case err := <-errCh:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("expected context.Canceled, got %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("RunProcess did not return within 10s after cancel")
	}
	if elapsed := time.Since(cancelStart); elapsed < 1500*time.Millisecond || elapsed > 8*time.Second {
		t.Fatalf("expected escalation past SIGINT grace to SIGTERM, took %v", elapsed)
	}
	if err := waitProcessGone(childPID, 2*time.Second); err != nil {
		t.Fatalf("child process %d with closed stdio and ignored SIGINT still alive after RunProcess returned: %v", childPID, err)
	}
}

func TestRunProcess_CancelBoundedWhenEscapedChildHoldsPipe(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	script := `
import signal, subprocess, sys, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
p = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(30)"],
    stdout=sys.stdout,
    stderr=sys.stderr,
    start_new_session=True,
)
print(f"CHILD_PID={p.pid}", flush=True)
time.sleep(30)
`
	childPIDCh := make(chan int, 1)
	errCh := make(chan error, 1)
	go func() {
		errCh <- RunProcess(ctx, ProcessSpec{
			Cmd:  "python3",
			Args: []string{"-c", script},
		}, func(stream, line string) {
			if strings.HasPrefix(line, "CHILD_PID=") {
				if pid, err := strconv.Atoi(strings.TrimPrefix(line, "CHILD_PID=")); err == nil {
					select {
					case childPIDCh <- pid:
					default:
					}
				}
			}
		})
	}()

	var childPID int
	select {
	case childPID = <-childPIDCh:
	case <-time.After(5 * time.Second):
		cancel()
		t.Fatal("timed out waiting for escaped CHILD_PID")
	}
	t.Cleanup(func() {
		_ = syscall.Kill(childPID, syscall.SIGKILL)
		_ = waitProcessGone(childPID, 2*time.Second)
	})
	if err := syscall.Kill(childPID, 0); err != nil {
		cancel()
		t.Fatalf("expected escaped child %d to be alive before cancel, got %v", childPID, err)
	}

	cancelStart := time.Now()
	cancel()

	var runErr error
	select {
	case runErr = <-errCh:
	case <-time.After(11 * time.Second):
		t.Fatal("RunProcess hung waiting on pipe held open by escaped child")
	}
	if !errors.Is(runErr, context.Canceled) {
		t.Fatalf("expected error wrapping context.Canceled, got %v", runErr)
	}
	if !strings.Contains(runErr.Error(), "管道") {
		t.Fatalf("expected clear pipe-drain timeout error, got %v", runErr)
	}
	if elapsed := time.Since(cancelStart); elapsed < 4*time.Second || elapsed > 9500*time.Millisecond {
		t.Fatalf("expected bounded post-SIGKILL pipe drain around 7s, took %v", elapsed)
	}
	// 确认脱离进程组的后代确实存活越过了 SIGKILL，验证触发的是有界管道超时而非进程自然关闭。
	if err := syscall.Kill(childPID, 0); err != nil {
		t.Fatalf("expected escaped child %d to outlive SIGKILL before cleanup, got %v", childPID, err)
	}
}

func waitProcessGone(pid int, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if err := syscall.Kill(pid, 0); errors.Is(err, syscall.ESRCH) {
			return nil
		}
		time.Sleep(50 * time.Millisecond)
	}
	return errors.New("process still exists")
}
