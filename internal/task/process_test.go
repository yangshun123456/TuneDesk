package task

import (
	"context"
	"errors"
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
