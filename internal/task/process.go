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
	"time"
)

const (
	scannerInitBuf = 64 * 1024
	scannerMaxBuf  = 1 << 20 // 1 MB，避免长 JSON 行被截断
	pipeDrainGrace = 2 * time.Second
)

// ProcessSpec 描述待启动子进程的命令与运行参数。
type ProcessSpec struct {
	Cmd  string
	Args []string
	Dir  string
	// Env 为空时继承当前进程环境；非空时按 os/exec 约定替换子进程环境变量。
	Env []string
	// OnStdin 可选：非空时由 RunProcess 创建 os.Pipe() 绑定子进程 stdin（避免 io.Pipe 导致的 cmd.Wait 死锁），
	// 并在 cmd.Start 成功后关闭父进程侧读端后移交写端所有权（由调用方负责 Close）。
	OnStdin func(stdin io.WriteCloser)
}

// RunProcess 启动隔离子进程树并实时按 \r / \n 分割输出。
// Unix 上通过独立进程组按 SIGINT -> 2s -> SIGTERM -> 3s -> SIGKILL 终止；
// Windows 上通过 Job Object（并辅以 taskkill /T /F 回退）清理整个进程树。
func RunProcess(ctx context.Context, spec ProcessSpec, onLine func(stream, line string)) error {
	if err := ctx.Err(); err != nil {
		return err
	}

	cmd := exec.Command(spec.Cmd, spec.Args...)
	cmd.Dir = spec.Dir
	if len(spec.Env) > 0 {
		cmd.Env = spec.Env
	}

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

	var (
		stdinR         *os.File
		stdinW         *os.File
		stdinHandedOff bool
		closeStdinROnce sync.Once
	)
	closeStdinR := func() {
		if stdinR == nil {
			return
		}
		closeStdinROnce.Do(func() {
			_ = stdinR.Close()
		})
	}
	if spec.OnStdin != nil {
		stdinR, stdinW, err = os.Pipe()
		if err != nil {
			_ = stdoutR.Close()
			_ = stdoutW.Close()
			_ = stderrR.Close()
			_ = stderrW.Close()
			return err
		}
		cmd.Stdin = stdinR
		defer func() {
			closeStdinR()
			if !stdinHandedOff && stdinW != nil {
				_ = stdinW.Close()
			}
		}()
	}

	var closeWritesOnce sync.Once
	closeWrites := func() {
		closeWritesOnce.Do(func() {
			_ = stdoutW.Close()
			_ = stderrW.Close()
		})
	}
	defer closeWrites()

	var closeReadsOnce sync.Once
	closeReads := func() {
		closeReadsOnce.Do(func() {
			_ = stdoutR.Close()
			_ = stderrR.Close()
		})
	}
	defer closeReads()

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

	// onWait 在子进程成功启动后调用：立即关闭父进程侧写端（及 stdin 读端）并启动读取协程，返回 allReadDone。
	onWait := func() <-chan struct{} {
		closeWrites()
		if spec.OnStdin != nil {
			closeStdinR()
			stdinHandedOff = true
			spec.OnStdin(stdinW)
		}
		scanWG.Add(2)
		go readStream("stdout", stdoutR)
		go readStream("stderr", stderrR)

		allReadDone := make(chan struct{})
		go func() {
			scanWG.Wait()
			close(allReadDone)
		}()
		return allReadDone
	}

	if err := runOSProcess(ctx, cmd, onWait, closeReads); err != nil {
		return err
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

func drainPipes(allReadDone <-chan struct{}, closeReads func(), timeout time.Duration) error {
	if waitOrTimeout(allReadDone, timeout) {
		return nil
	}
	// 超时说明仍有脱离隔离域的后代占用管道写端，主动关闭读端解除 scanner 阻塞避免永久持锁。
	closeReads()
	<-allReadDone
	return fmt.Errorf("进程终止后 %s 内输出管道仍未关闭（可能有脱离进程组的后代进程占用），已强制关闭读取端", timeout)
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
