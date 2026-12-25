package task

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestManager_HeavyMutexConflict(t *testing.T) {
	var (
		mu     sync.Mutex
		events []Event
	)
	m := NewManager(func(ev Event) {
		mu.Lock()
		events = append(events, ev)
		mu.Unlock()
	})

	trainID, err := m.AcquireHeavy(KindTrain, "LoRA 微调 Qwen2.5", func() {})
	if err != nil {
		t.Fatalf("expected first AcquireHeavy to succeed, got err: %v", err)
	}
	if trainID == "" {
		t.Fatal("expected non-empty task ID")
	}

	active := m.Active()
	if active == nil || active.ID != trainID || active.Kind != KindTrain || active.Title != "LoRA 微调 Qwen2.5" {
		t.Fatalf("unexpected active task: %+v", active)
	}

	_, err = m.AcquireHeavy(KindServe, "本地 API 服务", func() {})
	if err == nil {
		t.Fatal("expected second AcquireHeavy to return conflict error")
	}
	var conflict *ConflictError
	if !errors.As(err, &conflict) {
		t.Fatalf("expected *ConflictError, got %T: %v", err, err)
	}
	if conflict.Active.ID != trainID || conflict.Active.Kind != KindTrain || conflict.Active.Title != "LoRA 微调 Qwen2.5" {
		t.Fatalf("conflict.Active mismatch: %+v", conflict.Active)
	}
	if conflict.Error() == "" {
		t.Fatal("expected non-empty Chinese conflict error message")
	}

	// 错误的 taskID 不能释放当前锁
	m.ReleaseHeavy("wrong-id")
	if m.Active() == nil {
		t.Fatal("ReleaseHeavy with mismatched taskID must not clear active task")
	}

	// 正确的 taskID 可释放且幂等
	m.ReleaseHeavy(trainID)
	m.ReleaseHeavy(trainID)
	if m.Active() != nil {
		t.Fatal("expected active task to be nil after ReleaseHeavy")
	}

	// 释放后可重新获取新锁
	serveID, err := m.AcquireHeavy(KindServe, "本地 API 服务", func() {})
	if err != nil {
		t.Fatalf("expected AcquireHeavy after release to succeed, got %v", err)
	}
	if serveID == trainID {
		t.Fatalf("expected distinct task IDs, both were %q", trainID)
	}
	m.ReleaseHeavy(serveID)

	mu.Lock()
	defer mu.Unlock()
	if len(events) < 4 {
		t.Fatalf("expected at least 4 lifecycle events, got %d: %+v", len(events), events)
	}
}

func TestManager_HeavyAcquireRaceOnlyOneWins(t *testing.T) {
	m := NewManager(nil)
	const workers = 16
	var (
		wg        sync.WaitGroup
		winners   atomic.Int32
		conflicts atomic.Int32
	)
	start := make(chan struct{})
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			<-start
			_, err := m.AcquireHeavy(KindTrain, fmt.Sprintf("task-%d", idx), func() {})
			if err == nil {
				winners.Add(1)
				return
			}
			var conflict *ConflictError
			if errors.As(err, &conflict) {
				conflicts.Add(1)
				return
			}
			t.Errorf("unexpected error: %v", err)
		}(i)
	}
	close(start)
	wg.Wait()

	if winners.Load() != 1 || conflicts.Load() != workers-1 {
		t.Fatalf("expected 1 winner and %d conflicts, got winners=%d conflicts=%d", workers-1, winners.Load(), conflicts.Load())
	}
}

func TestManager_StopActiveReleasesWithoutDeadlock(t *testing.T) {
	m := NewManager(nil)
	var taskID string
	var err error
	cancelCalled := make(chan struct{}, 1)

	taskID, err = m.AcquireHeavy(KindServe, "本地 API 服务", func() {
		select {
		case cancelCalled <- struct{}{}:
		default:
		}
		// 模拟 cancelFn 内直接同步调用 ReleaseHeavy，不得死锁
		m.ReleaseHeavy(taskID)
	})
	if err != nil {
		t.Fatalf("AcquireHeavy failed: %v", err)
	}

	if err := m.StopActive(2 * time.Second); err != nil {
		t.Fatalf("StopActive failed: %v", err)
	}
	select {
	case <-cancelCalled:
	default:
		t.Fatal("expected cancelFn to be called")
	}

	newID, err := m.AcquireHeavy(KindFuse, "合并权重", func() {})
	if err != nil {
		t.Fatalf("expected AcquireHeavy after StopActive to succeed, got %v", err)
	}
	m.ReleaseHeavy(newID)
}

func TestManager_StopActiveTimeout(t *testing.T) {
	m := NewManager(nil)
	id, err := m.AcquireHeavy(KindExportGGUF, "导出 GGUF", func() {
		// 故意不释放
	})
	if err != nil {
		t.Fatalf("AcquireHeavy failed: %v", err)
	}
	defer m.ReleaseHeavy(id)

	if err := m.StopActive(50 * time.Millisecond); err == nil {
		t.Fatal("expected StopActive to return timeout error when task does not release")
	}
}

func TestManager_LightTasksConcurrentNoConflict(t *testing.T) {
	m := NewManager(nil)
	heavyID, err := m.AcquireHeavy(KindTrain, "训练中", func() {})
	if err != nil {
		t.Fatalf("AcquireHeavy failed: %v", err)
	}
	defer m.ReleaseHeavy(heavyID)

	lightKinds := []Kind{KindDownload, KindEnvInstall, KindDatasetOp}
	var wg sync.WaitGroup
	for _, k := range lightKinds {
		wg.Add(1)
		go func(kind Kind) {
			defer wg.Done()
			id := m.StartLight(kind, string(kind))
			m.UpdateProgress(id, 0.5, "进行中")
			m.AppendLog(id, "stdout", "line-1")
			m.FinishLight(id)
			logs := m.Logs(id)
			if len(logs) != 1 || logs[0].Line != "line-1" {
				t.Errorf("unexpected logs for light task %s: %+v", kind, logs)
			}
		}(k)
	}
	wg.Wait()

	if active := m.Active(); active == nil || active.ID != heavyID {
		t.Fatalf("light tasks must not disturb active heavy task, got %+v", active)
	}
}

func TestManager_LogsRingBufferAndCopySafety(t *testing.T) {
	m := NewManager(nil)
	id, err := m.AcquireHeavy(KindConvertMLX, "转换模型", func() {})
	if err != nil {
		t.Fatalf("AcquireHeavy failed: %v", err)
	}
	defer m.ReleaseHeavy(id)

	const total = 2050
	for i := 0; i < total; i++ {
		m.AppendLog(id, "stdout", fmt.Sprintf("log-%04d", i))
	}
	m.UpdateProgress(id, 0.75, "已完成 75%")

	active := m.Active()
	if active == nil || active.Progress != 0.75 || active.Message != "已完成 75%" {
		t.Fatalf("unexpected progress state: %+v", active)
	}

	logs := m.Logs(id)
	if len(logs) != 2000 {
		t.Fatalf("expected ring buffer cap 2000, got %d", len(logs))
	}
	if logs[0].Line != "log-0050" || logs[1999].Line != "log-2049" {
		t.Fatalf("unexpected ring buffer bounds: first=%q last=%q", logs[0].Line, logs[1999].Line)
	}
	if logs[0].Timestamp == 0 {
		t.Fatal("expected non-zero timestamp")
	}

	// 修改返回切片不能影响内部状态
	logs[0].Line = "mutated"
	logsAgain := m.Logs(id)
	if logsAgain[0].Line != "log-0050" {
		t.Fatalf("Logs must return a copy, got %q", logsAgain[0].Line)
	}
}

func TestManager_RecentTaskIDsAndPruning(t *testing.T) {
	m := NewManager(nil)

	activeID, err := m.AcquireHeavy(KindTrain, "active-train", func() {})
	if err != nil {
		t.Fatalf("AcquireHeavy failed: %v", err)
	}
	m.AppendLog(activeID, "stdout", "active line")

	lightID := m.StartLight(KindDownload, "active-download")
	m.AppendLog(lightID, "stdout", "light line")

	const finishedTotal = 55
	finishedIDs := make([]string, 0, finishedTotal)
	for i := 0; i < finishedTotal; i++ {
		id := m.StartLight(KindEnvInstall, fmt.Sprintf("done-%d", i))
		m.AppendLog(id, "stderr", fmt.Sprintf("err-%d", i))
		m.FinishLight(id)
		finishedIDs = append(finishedIDs, id)
	}

	recent := m.RecentTaskIDs(30)
	if len(recent) != 30 {
		t.Fatalf("len(RecentTaskIDs(30)) = %d, want 30", len(recent))
	}
	if recent[0] != activeID {
		t.Fatalf("expected active task %q first, got %q", activeID, recent[0])
	}
	newestFinished := finishedIDs[len(finishedIDs)-1]
	if recent[1] != newestFinished {
		t.Fatalf("expected newest finished task %q second, got %q", newestFinished, recent[1])
	}

	// 已结束任务日志应被裁剪，避免无限增长；活跃重任务与运行中轻任务日志保留。
	if logs := m.Logs(activeID); len(logs) != 1 {
		t.Fatalf("expected active task logs retained, got %v", logs)
	}
	if logs := m.Logs(lightID); len(logs) != 1 {
		t.Fatalf("expected running light task logs retained, got %v", logs)
	}
	if logs := m.Logs(finishedIDs[0]); len(logs) != 0 {
		t.Fatalf("expected oldest finished task %q logs pruned, got %v", finishedIDs[0], logs)
	}
	if logs := m.Logs(newestFinished); len(logs) != 1 {
		t.Fatalf("expected newest finished task %q logs retained, got %v", newestFinished, logs)
	}
	m.mu.Lock()
	retainedCount := len(m.logs)
	m.mu.Unlock()
	if retainedCount != maxRetainedLogTasks {
		t.Fatalf("retained log buffers = %d, want %d", retainedCount, maxRetainedLogTasks)
	}

	m.FinishLight(lightID)
	m.ReleaseHeavy(activeID)
}

func TestAppendLogStripsANSISequences(t *testing.T) {
	m := NewManager(nil)
	id := m.StartLight(KindDatasetOp, "ansi-test")
	m.AppendLog(id, "stdout", "\x1b[38;5;244m  10\x1b[0m  \x1b[1;32m2.405 ▼\x1b[0m \x1b[?25l\x1b]0;title\x07ok")
	logs := m.Logs(id)
	if len(logs) != 1 {
		t.Fatalf("expected 1 log line, got %d", len(logs))
	}
	want := "  10  2.405 ▼ ok"
	if logs[0].Line != want {
		t.Fatalf("got %q, want %q", logs[0].Line, want)
	}
	m.FinishLight(id)
}
