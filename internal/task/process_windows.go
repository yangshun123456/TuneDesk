//go:build windows

package task

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
	"syscall"
	"time"
	"unsafe"
)

const (
	createNewProcessGroup             = 0x00000200
	jobObjectExtendedLimitInformation = 9
	jobObjectLimitKillOnJobClose      = 0x00002000
	processSetQuota                   = 0x0100
	processTerminate                  = 0x0001
	postKillGrace                     = 2 * time.Second
	taskkillTimeout                   = 5 * time.Second
)

var (
	modKernel32                  = syscall.NewLazyDLL("kernel32.dll")
	procCreateJobObjectW         = modKernel32.NewProc("CreateJobObjectW")
	procSetInformationJobObject  = modKernel32.NewProc("SetInformationJobObject")
	procAssignProcessToJobObject = modKernel32.NewProc("AssignProcessToJobObject")
	procTerminateJobObject       = modKernel32.NewProc("TerminateJobObject")
)

type jobObjectBasicLimitInformation struct {
	PerProcessUserTimeLimit int64
	PerJobUserTimeLimit     int64
	LimitFlags              uint32
	MinimumWorkingSetSize   uintptr
	MaximumWorkingSetSize   uintptr
	ActiveProcessLimit      uint32
	Affinity                uintptr
	PriorityClass           uint32
	SchedulingClass         uint32
}

type ioCounters struct {
	ReadOperationCount  uint64
	WriteOperationCount uint64
	OtherOperationCount uint64
	ReadTransferCount   uint64
	WriteTransferCount  uint64
	OtherTransferCount  uint64
}

type jobObjectExtendedLimitInformationStruct struct {
	BasicLimitInformation jobObjectBasicLimitInformation
	IoInfo                ioCounters
	ProcessMemoryLimit    uintptr
	JobMemoryLimit        uintptr
	PeakProcessMemoryUsed uintptr
	PeakJobMemoryUsed     uintptr
}

func runOSProcess(ctx context.Context, cmd *exec.Cmd, onWait func() <-chan struct{}, closeReads func()) error {
	// CREATE_NEW_PROCESS_GROUP 隔离控制台信号；HideWindow 避免拉起 Python/uv/llama-server 时闪烁黑框。
	cmd.SysProcAttr = &syscall.SysProcAttr{
		CreationFlags: createNewProcessGroup,
		HideWindow:    true,
	}
	if err := cmd.Start(); err != nil {
		return err
	}

	pid := cmd.Process.Pid
	// 在启动 Wait 之前绑定 Job Object，确保 PID 有效；若创建或绑定失败，取消时仍会回退至 taskkill。
	job, _ := createAndAssignJob(pid)
	closeJob := func() {
		if job != 0 {
			_ = syscall.CloseHandle(job)
			job = 0
		}
	}
	defer closeJob()

	allReadDone := onWait()
	pw := startProcessWait(cmd)

	select {
	case <-pw.done:
		// 领导进程已退出，正常排空管道；若排空期间 ctx 被取消，仍需清理残留进程树并限定排空时间。
		select {
		case <-allReadDone:
			return pw.err
		case <-ctx.Done():
			if termErr := terminateWindowsProcessTree(pid, job, closeJob, pw.done, allReadDone, closeReads); termErr != nil {
				return errors.Join(ctx.Err(), termErr)
			}
			return ctx.Err()
		}
	case <-ctx.Done():
		if termErr := terminateWindowsProcessTree(pid, job, closeJob, pw.done, allReadDone, closeReads); termErr != nil {
			return errors.Join(ctx.Err(), termErr)
		}
		return ctx.Err()
	}
}

func createAndAssignJob(pid int) (syscall.Handle, error) {
	r1, _, callErr := procCreateJobObjectW.Call(0, 0)
	if r1 == 0 {
		return 0, callErr
	}
	job := syscall.Handle(r1)

	info := jobObjectExtendedLimitInformationStruct{
		BasicLimitInformation: jobObjectBasicLimitInformation{
			LimitFlags: jobObjectLimitKillOnJobClose,
		},
	}
	if err := procSetInformationJobObject.Find(); err != nil {
		_ = syscall.CloseHandle(job)
		return 0, fmt.Errorf("查找 SetInformationJobObject 失败: %w", err)
	}
	// 先 Find 再直接通过 syscall.SyscallN 传入 &info，遵循 unsafe.Pointer 规则 (4)，避免 LazyProc.Call 触发 safepoint。
	ok, _, callErr := syscall.SyscallN(
		procSetInformationJobObject.Addr(),
		uintptr(job),
		uintptr(jobObjectExtendedLimitInformation),
		uintptr(unsafe.Pointer(&info)),
		unsafe.Sizeof(info),
	)
	if ok == 0 {
		_ = syscall.CloseHandle(job)
		return 0, fmt.Errorf("SetInformationJobObject 调用失败: %w", callErr)
	}

	procHandle, err := syscall.OpenProcess(processSetQuota|processTerminate, false, uint32(pid))
	if err != nil {
		_ = syscall.CloseHandle(job)
		return 0, err
	}
	defer syscall.CloseHandle(procHandle)

	ok, _, callErr = procAssignProcessToJobObject.Call(uintptr(job), uintptr(procHandle))
	if ok == 0 {
		_ = syscall.CloseHandle(job)
		return 0, callErr
	}
	return job, nil
}

func terminateJobObject(job syscall.Handle, exitCode uint32) error {
	ok, _, callErr := procTerminateJobObject.Call(uintptr(job), uintptr(exitCode))
	if ok == 0 {
		return callErr
	}
	return nil
}

func terminateWindowsProcessTree(pid int, job syscall.Handle, closeJob func(), leaderDone, allReadDone <-chan struct{}, closeReads func()) error {
	var (
		jobErr   error
		exited   bool
		needKill = job == 0
	)
	if job != 0 {
		jobErr = terminateJobObject(job, 1)
		// 立即关闭句柄以触发 JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE 兜底清理。
		closeJob()
		if jobErr == nil {
			exited = waitOrTimeout(leaderDone, postKillGrace)
		}
		if jobErr != nil || !exited {
			needKill = true
		}
	}

	var errs []error
	if needKill {
		taskkillErr := runTaskkill(pid)
		exited = waitOrTimeout(leaderDone, postKillGrace)
		if !exited {
			if jobErr != nil {
				errs = append(errs, fmt.Errorf("终止 Job Object（PID %d）失败: %w", pid, jobErr))
			}
			if taskkillErr != nil {
				errs = append(errs, fmt.Errorf("taskkill 清理进程树（PID %d）失败: %w", pid, taskkillErr))
			}
			errs = append(errs, fmt.Errorf("进程树 %d 在强制终止后 %s 内仍未完全退出", pid, postKillGrace))
		}
	}

	if err := drainPipes(allReadDone, closeReads, pipeDrainGrace); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

func runTaskkill(pid int) error {
	ctx, cancel := context.WithTimeout(context.Background(), taskkillTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, "taskkill", "/T", "/F", "/PID", strconv.Itoa(pid))
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	return cmd.Run()
}
