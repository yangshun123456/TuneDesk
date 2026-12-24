package task

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
	"syscall"
	"time"
)

const (
	scannerInitBuf   = 64 * 1024
	scannerMaxBuf    = 1 << 20 // 1 MB，避免长 JSON 行被截断
	sigintGrace      = 2 * time.Second
	sigtermGrace     = 3 * time.Second
	postKillGrace    = 2 * time.Second
	pipeDrainGrace   = 2 * time.Second
	pgidPollInterval = 50 * time.Millisecond
)

// ProcessSpec 描述待启动子进程的命令与运行参数。
type ProcessSpec struct {
	Cmd  string
	Args []string
	Dir  string
	// Env 为空时继承当前进程环境；非空时按 os/exec 约定替换子进程环境变量。
	Env []string
}

// RunProcess 启动独立进程组（Setpgid）子进程并实时按 \r / \n 分割输出。
// 当 ctx 取消时，按 SIGINT -> 2s -> SIGTERM -> 3s -> SIGKILL 逐级终止负 PGID。
func RunProcess(ctx context.Context, spec ProcessSpec, onLine func(stream, line string)) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	cmd := exec.Command(spec.Cmd, spec.Args...)
	cmd.Dir = spec.Dir
	if len(spec.Env) > 0 {
		cmd.Env = spec.Env
	}
	// 使用独立进程组，确保取消时可一并清理子进程及其派生的全部后代进程。
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}

	stdoutR, stdoutW, err := os.Pipe()
	if err != nil {
		return err
	}
	stderrR, stderrW, err := os.Pipe()
	if err != nil {
		_ = stdoutR.Close()
		_ = stdoutW.Close()
		return err
	}
	cmd.Stdout = stdoutW
	cmd.Stderr = stderrW

	if err := cmd.Start(); err != nil {
		_ = stdoutR.Close()
		_ = stdoutW.Close()
		_ = stderrR.Close()
		_ = stderrW.Close()
		return err
	}
	// 父进程启动子进程后立即关闭写端，确保 EOF 仅受子进程侧控制且读端生命周期由本函数托管。
	_ = stdoutW.Close()
	_ = stderrW.Close()

	var closeReadsOnce sync.Once
	closeReads := func() {
		closeReadsOnce.Do(func() {
			_ = stdoutR.Close()
			_ = stderrR.Close()
		})
	}
	defer closeReads()

	pgid := cmd.Process.Pid
	pw := startProcessWait(cmd)

	var (
		scanWG  sync.WaitGroup
		lineMu  sync.Mutex
		errMu   sync.Mutex
		scanErr error
	)
	emitLine := func(stream, line string) {
		if onLine == nil {
			return
		}
		lineMu.Lock()
		onLine(stream, line)
		lineMu.Unlock()
	}
	recordScanErr := func(err error) {
		if err == nil {
			return
		}
		errMu.Lock()
		scanErr = errors.Join(scanErr, err)
		errMu.Unlock()
	}

	readStream := func(stream string, r io.Reader) {
		defer scanWG.Done()
		scanner := bufio.NewScanner(r)
		scanner.Buffer(make([]byte, scannerInitBuf), scannerMaxBuf)
		scanner.Split(newCRLFSplitter())
		for scanner.Scan() {
			emitLine(stream, scanner.Text())
		}
		if err := scanner.Err(); err != nil {
			recordScanErr(err)
			// 排空管道剩余字节，防止子进程因 stdout/stderr 写满而阻塞。
			_, _ = io.Copy(io.Discard, r)
		}
	}

	scanWG.Add(2)
	go readStream("stdout", stdoutR)
	go readStream("stderr", stderrR)

	allReadDone := make(chan struct{})
	go func() {
		scanWG.Wait()
		close(allReadDone)
	}()

	canceled := false
	var termErr error
	select {
	case <-pw.done:
		// 领导进程已退出，正常排空管道；若排空期间 ctx 被取消，仍需清理残留进程组并限定排空时间。
		select {
		case <-allReadDone:
		case <-ctx.Done():
			canceled = true
			termErr = terminateProcessGroup(pgid, pw.done, allReadDone, closeReads)
		}
	case <-ctx.Done():
		canceled = true
		termErr = terminateProcessGroup(pgid, pw.done, allReadDone, closeReads)
	}

	if canceled {
		if termErr != nil {
			return errors.Join(ctx.Err(), termErr)
		}
		return ctx.Err()
	}
	if pw.err != nil {
		return pw.err
	}
	return scanErr
}

type processWaiter struct {
	done chan struct{}
	err  error
}

func startProcessWait(cmd *exec.Cmd) *processWaiter {
	pw := &processWaiter{done: make(chan struct{})}
	go func() {
		pw.err = cmd.Wait()
		close(pw.done)
	}()
	return pw
}

func terminateProcessGroup(pgid int, leaderDone, allReadDone <-chan struct{}, closeReads func()) error {
	_ = signalGroup(pgid, syscall.SIGINT)
	if waitGroupExit(pgid, leaderDone, sigintGrace) {
		return drainPipes(allReadDone, closeReads, pipeDrainGrace)
	}
	_ = signalGroup(pgid, syscall.SIGTERM)
	if waitGroupExit(pgid, leaderDone, sigtermGrace) {
		return drainPipes(allReadDone, closeReads, pipeDrainGrace)
	}
	_ = signalGroup(pgid, syscall.SIGKILL)
	var errs []error
	if !waitGroupExit(pgid, leaderDone, postKillGrace) {
		errs = append(errs, fmt.Errorf("进程组 %d 在 SIGKILL 后 %s 内仍未完全退出", pgid, postKillGrace))
	}
	if err := drainPipes(allReadDone, closeReads, pipeDrainGrace); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

// waitGroupExit 先等待领导进程被 Wait 回收，再轮询负 PGID 确认同组无残留后代进程。
func waitGroupExit(pgid int, leaderDone <-chan struct{}, timeout time.Duration) bool {
	deadline := time.Now().Add(timeout)
	if !waitOrTimeout(leaderDone, time.Until(deadline)) {
		return false
	}
	if isProcessGroupGone(pgid) {
		return true
	}
	remaining := time.Until(deadline)
	if remaining <= 0 {
		return isProcessGroupGone(pgid)
	}
	ticker := time.NewTicker(pgidPollInterval)
	defer ticker.Stop()
	timer := time.NewTimer(remaining)
	defer timer.Stop()
	for {
		select {
		case <-ticker.C:
			if isProcessGroupGone(pgid) {
				return true
			}
		case <-timer.C:
			return isProcessGroupGone(pgid)
		}
	}
}

func drainPipes(allReadDone <-chan struct{}, closeReads func(), timeout time.Duration) error {
	if waitOrTimeout(allReadDone, timeout) {
		return nil
	}
	// 超时说明仍有脱离进程组的后代占用管道写端，主动关闭读端解除 scanner 阻塞避免永久持锁。
	closeReads()
	<-allReadDone
	return fmt.Errorf("进程终止后 %s 内输出管道仍未关闭（可能有脱离进程组的后代进程占用），已强制关闭读取端", timeout)
}

func isProcessGroupGone(pgid int) bool {
	return errors.Is(syscall.Kill(-pgid, 0), syscall.ESRCH)
}

func signalGroup(pgid int, sig syscall.Signal) error {
	err := syscall.Kill(-pgid, sig)
	if errors.Is(err, syscall.ESRCH) {
		return nil
	}
	return err
}

func waitOrTimeout(done <-chan struct{}, timeout time.Duration) bool {
	select {
	case <-done:
		return true
	default:
	}
	if timeout <= 0 {
		return false
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()
	select {
	case <-done:
		return true
	case <-timer.C:
		return false
	}
}

// newCRLFSplitter 返回同时支持 \n、\r 与 \r\n 的实时分割函数：
// 遇到 chunk 末尾的 \r 立即吐出行以保证 tqdm 等进度条实时刷新，并吞掉下一 chunk 开头对应的 \n。
func newCRLFSplitter() bufio.SplitFunc {
	var prevCR bool
	return func(data []byte, atEOF bool) (int, []byte, error) {
		if len(data) == 0 {
			return 0, nil, nil
		}
		if prevCR {
			prevCR = false
			if data[0] == '\n' {
				return 1, nil, nil
			}
		}
		for i := 0; i < len(data); i++ {
			switch data[i] {
			case '\n':
				return i + 1, data[:i], nil
			case '\r':
				if i+1 < len(data) {
					if data[i+1] == '\n' {
						return i + 2, data[:i], nil
					}
					return i + 1, data[:i], nil
				}
				prevCR = true
				return i + 1, data[:i], nil
			}
		}
		if atEOF {
			return len(data), data, nil
		}
		return 0, nil, nil
	}
}
