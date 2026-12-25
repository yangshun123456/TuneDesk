//go:build !windows

package task

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"syscall"
	"time"
)

const (
	sigintGrace      = 2 * time.Second
	sigtermGrace     = 3 * time.Second
	postKillGrace    = 2 * time.Second
	pgidPollInterval = 50 * time.Millisecond
)

func runOSProcess(ctx context.Context, cmd *exec.Cmd, onWait func() <-chan struct{}, closeReads func()) error {
	// 使用独立进程组，确保取消时可一并清理子进程及其派生的全部后代进程。
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		return err
	}

	pgid := cmd.Process.Pid
	allReadDone := onWait()
	pw := startProcessWait(cmd)

	select {
	case <-pw.done:
		// 领导进程已退出，正常排空管道；若排空期间 ctx 被取消，仍需清理残留进程组并限定排空时间。
		select {
		case <-allReadDone:
			return pw.err
		case <-ctx.Done():
			if termErr := terminateProcessGroup(pgid, pw.done, allReadDone, closeReads); termErr != nil {
				return errors.Join(ctx.Err(), termErr)
			}
			return ctx.Err()
		}
	case <-ctx.Done():
		if termErr := terminateProcessGroup(pgid, pw.done, allReadDone, closeReads); termErr != nil {
			return errors.Join(ctx.Err(), termErr)
		}
		return ctx.Err()
	}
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
