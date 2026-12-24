package task

import (
	"bufio"
	"context"
	"errors"
	"io"
	"os/exec"
	"sync"
	"syscall"
	"time"
)

const (
	scannerInitBuf = 64 * 1024
	scannerMaxBuf  = 1 << 20 // 1 MB，避免长 JSON 行被截断
	sigintGrace    = 2 * time.Second
	sigtermGrace   = 3 * time.Second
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

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return err
	}

	if err := cmd.Start(); err != nil {
		return err
	}
	pgid := cmd.Process.Pid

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
	go readStream("stdout", stdout)
	go readStream("stderr", stderr)

	allReadDone := make(chan struct{})
	go func() {
		scanWG.Wait()
		close(allReadDone)
	}()

	canceled := false
	select {
	case <-allReadDone:
	case <-ctx.Done():
		canceled = true
		terminateProcessGroup(pgid, allReadDone)
	}

	// 严格在所有管道读取完毕与信号升级结束后再 Wait，既回收僵尸进程也避免 PGID 被复用。
	waitErr := cmd.Wait()
	if canceled {
		return ctx.Err()
	}
	if waitErr != nil {
		return waitErr
	}
	return scanErr
}

func terminateProcessGroup(pgid int, done <-chan struct{}) {
	_ = signalGroup(pgid, syscall.SIGINT)
	if waitOrTimeout(done, sigintGrace) {
		return
	}
	_ = signalGroup(pgid, syscall.SIGTERM)
	if waitOrTimeout(done, sigtermGrace) {
		return
	}
	_ = signalGroup(pgid, syscall.SIGKILL)
	<-done
}

func signalGroup(pgid int, sig syscall.Signal) error {
	err := syscall.Kill(-pgid, sig)
	if errors.Is(err, syscall.ESRCH) {
		return nil
	}
	return err
}

func waitOrTimeout(done <-chan struct{}, timeout time.Duration) bool {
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
