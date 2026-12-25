package task

import (
	"fmt"
	"regexp"
	"sync"
	"time"
)

var reLogANSI = regexp.MustCompile(`\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?]*[ -/]*[@-~]`)

// Kind 表示任务类型，分为互斥重任务与可并行轻任务。
type Kind string

const (
	// 互斥重任务：受 Apple Silicon 统一内存与单 GPU 约束，同一时刻仅允许一个运行。
	KindTrain       Kind = "train"
	KindFuse        Kind = "fuse"
	KindExportGGUF  Kind = "export_gguf"
	KindConvertMLX  Kind = "convert_mlx"
	KindServe       Kind = "serve"
	KindCompareEval Kind = "compare_eval"

	// 并行轻任务：可与重任务及其他轻任务同时执行。
	KindDownload   Kind = "download"
	KindEnvInstall Kind = "env_install"
	KindDatasetOp  Kind = "dataset_op"
)

// 事件类型常量，供上层桥接到 Wails EventsEmit。
const (
	EventStarted  = "task:started"
	EventStopped  = "task:stopped"
	EventProgress = "task:progress"
	EventLog      = "task:log"
)

const (
	maxLogLines         = 2000
	maxRetainedLogTasks = 50
)

// IsHeavy 判断任务类型是否属于互斥重任务。
func (k Kind) IsHeavy() bool {
	switch k {
	case KindTrain, KindFuse, KindExportGGUF, KindConvertMLX, KindServe, KindCompareEval:
		return true
	default:
		return false
	}
}

func kindLabel(k Kind) string {
	switch k {
	case KindTrain:
		return "模型训练"
	case KindFuse:
		return "合并权重"
	case KindExportGGUF:
		return "导出 GGUF"
	case KindConvertMLX:
		return "模型转换"
	case KindServe:
		return "本地 API 服务"
	case KindCompareEval:
		return "对比评测"
	case KindDownload:
		return "模型下载"
	case KindEnvInstall:
		return "环境安装"
	case KindDatasetOp:
		return "数据处理"
	default:
		return string(k)
	}
}

// ActiveTask 描述当前正在执行的重任务快照。
type ActiveTask struct {
	ID        string    `json:"id"`
	Kind      Kind      `json:"kind"`
	Title     string    `json:"title"`
	StartedAt time.Time `json:"started_at"`
	Progress  float64   `json:"progress"`
	Message   string    `json:"message"`
}

// Event 表示任务生命周期、进度或日志事件。
type Event struct {
	Type    string `json:"type"`
	TaskID  string `json:"task_id"`
	Kind    Kind   `json:"kind"`
	Payload any    `json:"payload,omitempty"`
}

// ProgressPayload 表示任务进度更新事件负载。
type ProgressPayload struct {
	Progress float64 `json:"progress"`
	Message  string  `json:"message"`
}

// LogLine 表示单条任务输出日志。
type LogLine struct {
	Stream    string `json:"stream"`
	Line      string `json:"line"`
	Timestamp int64  `json:"timestamp"`
}

// ConflictError 在已有重任务占锁时返回，携带活跃任务快照供 UI 提示用户处理。
type ConflictError struct {
	Active ActiveTask
}

func (e *ConflictError) Error() string {
	name := e.Active.Title
	if name == "" {
		name = kindLabel(e.Active.Kind)
	}
	if e.Active.Kind == KindServe {
		return fmt.Sprintf("当前正在运行「%s」（本地 API 服务），请先暂停 API 服务后再执行此操作。", name)
	}
	return fmt.Sprintf("当前已有重任务「%s」（%s）正在运行，请等待其完成或先停止后再试。", name, kindLabel(e.Active.Kind))
}

type logRing struct {
	buf   []LogLine
	head  int
	count int
	cap   int
}

func newLogRing(capacity int) *logRing {
	return &logRing{
		buf: make([]LogLine, capacity),
		cap: capacity,
	}
}

func (r *logRing) append(line LogLine) {
	if r.count < r.cap {
		r.buf[(r.head+r.count)%r.cap] = line
		r.count++
		return
	}
	r.buf[r.head] = line
	r.head = (r.head + 1) % r.cap
}

func (r *logRing) snapshot() []LogLine {
	if r.count == 0 {
		return nil
	}
	out := make([]LogLine, r.count)
	for i := 0; i < r.count; i++ {
		out[i] = r.buf[(r.head+i)%r.cap]
	}
	return out
}

// Manager 负责全局重任务互斥锁、并行轻任务事件广播与任务日志环形缓冲。
type Manager struct {
	mu         sync.Mutex
	seq        uint64
	active     *ActiveTask
	activeDone chan struct{}
	cancelFn   func()
	lightTasks map[string]Kind
	taskKinds  map[string]Kind
	logs       map[string]*logRing
	logOrder   []string // 按最近写入时间从旧到新排列，末尾为最新
	emit       func(Event)
}

// NewManager 创建一个任务管理器；emit 可为 nil，且始终在锁外调用以避免死锁。
func NewManager(emit func(Event)) *Manager {
	return &Manager{
		lightTasks: make(map[string]Kind),
		taskKinds:  make(map[string]Kind),
		logs:       make(map[string]*logRing),
		emit:       emit,
	}
}

// AcquireHeavy 原子检查并获取全局重任务互斥锁；若已被占用则返回 *ConflictError。
func (m *Manager) AcquireHeavy(kind Kind, title string, cancelFn func()) (string, error) {
	m.mu.Lock()
	if m.active != nil {
		snapshot := *m.active
		m.mu.Unlock()
		return "", &ConflictError{Active: snapshot}
	}

	m.seq++
	id := fmt.Sprintf("%s-%d", kind, m.seq)
	task := &ActiveTask{
		ID:        id,
		Kind:      kind,
		Title:     title,
		StartedAt: time.Now(),
	}
	m.active = task
	m.activeDone = make(chan struct{})
	m.cancelFn = cancelFn
	m.taskKinds[id] = kind
	snapshot := *task
	m.mu.Unlock()

	m.safeEmit(Event{
		Type:    EventStarted,
		TaskID:  id,
		Kind:    kind,
		Payload: snapshot,
	})
	return id, nil
}

// ReleaseHeavy 幂等释放互斥锁，仅当 taskID 与当前活跃重任务匹配时生效。
func (m *Manager) ReleaseHeavy(taskID string) {
	m.mu.Lock()
	if m.active == nil || m.active.ID != taskID {
		m.mu.Unlock()
		return
	}
	snapshot := *m.active
	done := m.activeDone
	m.active = nil
	m.activeDone = nil
	m.cancelFn = nil
	close(done)
	m.mu.Unlock()

	m.safeEmit(Event{
		Type:    EventStopped,
		TaskID:  snapshot.ID,
		Kind:    snapshot.Kind,
		Payload: snapshot,
	})
}

// StopActive 在锁外调用当前重任务的 cancelFn，并等待其在 timeout 内释放锁。
func (m *Manager) StopActive(timeout time.Duration) error {
	m.mu.Lock()
	if m.active == nil {
		m.mu.Unlock()
		return nil
	}
	cancelFn := m.cancelFn
	done := m.activeDone
	activeID := m.active.ID
	activeTitle := m.active.Title
	m.mu.Unlock()

	if cancelFn != nil {
		cancelFn()
	}

	if timeout <= 0 {
		select {
		case <-done:
			return nil
		default:
			return fmt.Errorf("停止任务「%s」（%s）超时：任务尚未释放资源。", activeTitle, activeID)
		}
	}

	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case <-done:
		return nil
	case <-timer.C:
		return fmt.Errorf("停止任务「%s」（%s）超时（%s）：任务尚未释放资源。", activeTitle, activeID, timeout)
	}
}

// Active 返回当前活跃重任务的副本；若无运行中的重任务则返回 nil。
func (m *Manager) Active() *ActiveTask {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.active == nil {
		return nil
	}
	cp := *m.active
	return &cp
}

// StartLight 注册一个可并行的轻任务（不占用重任务锁），返回其唯一任务 ID。
func (m *Manager) StartLight(kind Kind, title string) string {
	m.mu.Lock()
	m.seq++
	id := fmt.Sprintf("%s-%d", kind, m.seq)
	m.lightTasks[id] = kind
	m.taskKinds[id] = kind
	snapshot := ActiveTask{
		ID:        id,
		Kind:      kind,
		Title:     title,
		StartedAt: time.Now(),
	}
	m.mu.Unlock()

	m.safeEmit(Event{
		Type:    EventStarted,
		TaskID:  id,
		Kind:    kind,
		Payload: snapshot,
	})
	return id
}

// FinishLight 幂等结束轻任务并广播停止事件，其日志仍可通过 Logs 查询。
func (m *Manager) FinishLight(taskID string) {
	m.mu.Lock()
	kind, ok := m.lightTasks[taskID]
	if !ok {
		m.mu.Unlock()
		return
	}
	delete(m.lightTasks, taskID)
	m.mu.Unlock()

	m.safeEmit(Event{
		Type:   EventStopped,
		TaskID: taskID,
		Kind:   kind,
	})
}

// UpdateProgress 更新任务进度；若为当前活跃重任务则同步更新其快照，并广播进度事件。
func (m *Manager) UpdateProgress(taskID string, progress float64, msg string) {
	m.mu.Lock()
	kind := m.taskKinds[taskID]
	if m.active != nil && m.active.ID == taskID {
		m.active.Progress = progress
		m.active.Message = msg
	}
	if _, hasLogs := m.logs[taskID]; hasLogs {
		m.touchLogOrderLocked(taskID)
	}
	m.mu.Unlock()

	m.safeEmit(Event{
		Type:   EventProgress,
		TaskID: taskID,
		Kind:   kind,
		Payload: ProgressPayload{
			Progress: progress,
			Message:  msg,
		},
	})
}

// AppendLog 向指定任务的 2000 行环形缓冲追加一行日志（自动清理 ANSI 终端转义码），并广播日志事件。
func (m *Manager) AppendLog(taskID string, stream, line string) {
	cleaned := reLogANSI.ReplaceAllString(line, "")
	entry := LogLine{
		Stream:    stream,
		Line:      cleaned,
		Timestamp: time.Now().UnixMilli(),
	}

	m.mu.Lock()
	ring, ok := m.logs[taskID]
	if !ok {
		ring = newLogRing(maxLogLines)
		m.logs[taskID] = ring
	}
	ring.append(entry)
	m.touchLogOrderLocked(taskID)
	m.pruneFinishedLogsLocked()
	kind := m.taskKinds[taskID]
	m.mu.Unlock()

	m.safeEmit(Event{
		Type:    EventLog,
		TaskID:  taskID,
		Kind:    kind,
		Payload: entry,
	})
}

// Logs 返回指定任务最近最多 2000 行日志的副本（按时间正序）。
func (m *Manager) Logs(taskID string) []LogLine {
	m.mu.Lock()
	defer m.mu.Unlock()
	ring, ok := m.logs[taskID]
	if !ok {
		return nil
	}
	return ring.snapshot()
}

// RecentTaskIDs 返回活跃任务 ID 以及最近写入日志或更新进度的任务 ID（去重，最多 limit 条）。
func (m *Manager) RecentTaskIDs(limit int) []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	if limit <= 0 {
		return nil
	}

	out := make([]string, 0, limit)
	seen := make(map[string]struct{}, limit)
	if m.active != nil {
		out = append(out, m.active.ID)
		seen[m.active.ID] = struct{}{}
	}
	for i := len(m.logOrder) - 1; i >= 0 && len(out) < limit; i-- {
		id := m.logOrder[i]
		if _, dup := seen[id]; dup {
			continue
		}
		seen[id] = struct{}{}
		out = append(out, id)
	}
	return out
}

func (m *Manager) touchLogOrderLocked(taskID string) {
	for i := len(m.logOrder) - 1; i >= 0; i-- {
		if m.logOrder[i] == taskID {
			if i == len(m.logOrder)-1 {
				return
			}
			copy(m.logOrder[i:], m.logOrder[i+1:])
			m.logOrder[len(m.logOrder)-1] = taskID
			return
		}
	}
	m.logOrder = append(m.logOrder, taskID)
}

func (m *Manager) pruneFinishedLogsLocked() {
	for len(m.logs) > maxRetainedLogTasks {
		pruned := false
		for i, id := range m.logOrder {
			if m.active != nil && m.active.ID == id {
				continue
			}
			if _, isLight := m.lightTasks[id]; isLight {
				continue
			}
			delete(m.logs, id)
			delete(m.taskKinds, id)
			m.logOrder = append(m.logOrder[:i], m.logOrder[i+1:]...)
			pruned = true
			break
		}
		if !pruned {
			return
		}
	}
}

func (m *Manager) safeEmit(ev Event) {
	if m.emit != nil {
		m.emit(ev)
	}
}
