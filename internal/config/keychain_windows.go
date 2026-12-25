//go:build windows

package config

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"syscall"
	"unsafe"
)

const (
	credTypeGeneric         = 1
	credPersistLocalMachine = 2
	credMaxBlobSize         = 512 * 5
	winErrNotFound          = syscall.Errno(1168)
)

var (
	advapi32DLL     = syscall.NewLazyDLL("advapi32.dll")
	procCredReadW   = advapi32DLL.NewProc("CredReadW")
	procCredWriteW  = advapi32DLL.NewProc("CredWriteW")
	procCredDeleteW = advapi32DLL.NewProc("CredDeleteW")
	procCredFree    = advapi32DLL.NewProc("CredFree")
)

// windowsCredential 与 Win32 CREDENTIALW 结构体布局保持一致。
type windowsCredential struct {
	Flags              uint32
	Type               uint32
	TargetName         *uint16
	Comment            *uint16
	LastWritten        syscall.Filetime
	CredentialBlobSize uint32
	CredentialBlob     *byte
	Persist            uint32
	AttributeCount     uint32
	Attributes         uintptr
	TargetAlias        *uint16
	UserName           *uint16
}

func newDefaultKeychainBackend() KeychainBackend {
	return windowsCredentialBackend{}
}

type windowsCredentialBackend struct{}

func (windowsCredentialBackend) Get(service, account string) (string, error) {
	if err := procCredReadW.Find(); err != nil {
		return "", fmt.Errorf("advapi32 CredReadW unavailable: %w", err)
	}
	if err := procCredFree.Find(); err != nil {
		return "", fmt.Errorf("advapi32 CredFree unavailable: %w", err)
	}
	targetPtr, err := syscall.UTF16PtrFromString(service + ":" + account)
	if err != nil {
		return "", fmt.Errorf("encode credential target: %w", err)
	}

	var cred *windowsCredential
	// 先 Find 再直接通过 syscall.SyscallN 传入指针，遵循 unsafe.Pointer 规则 (4)。
	r1, _, callErr := syscall.SyscallN(
		procCredReadW.Addr(),
		uintptr(unsafe.Pointer(targetPtr)),
		credTypeGeneric,
		0,
		uintptr(unsafe.Pointer(&cred)),
	)
	runtime.KeepAlive(targetPtr)
	if r1 == 0 {
		if errors.Is(callErr, winErrNotFound) {
			return "", ErrTokenNotFound
		}
		return "", fmt.Errorf("CredReadW: %w", callErr)
	}
	if cred == nil {
		return "", ErrTokenNotFound
	}
	defer syscall.SyscallN(procCredFree.Addr(), uintptr(unsafe.Pointer(cred)))

	if cred.CredentialBlob == nil || cred.CredentialBlobSize == 0 {
		return "", ErrTokenNotFound
	}
	blob := unsafe.Slice(cred.CredentialBlob, int(cred.CredentialBlobSize))
	return strings.TrimSpace(string(blob)), nil
}

func (w windowsCredentialBackend) Set(service, account, value string) error {
	if err := procCredWriteW.Find(); err != nil {
		return fmt.Errorf("advapi32 CredWriteW unavailable: %w", err)
	}
	blob := []byte(value)
	if len(blob) == 0 {
		return w.Delete(service, account)
	}
	if len(blob) > credMaxBlobSize {
		return fmt.Errorf("credential blob exceeds Windows limit of %d bytes", credMaxBlobSize)
	}

	targetPtr, err := syscall.UTF16PtrFromString(service + ":" + account)
	if err != nil {
		return fmt.Errorf("encode credential target: %w", err)
	}
	userPtr, err := syscall.UTF16PtrFromString(account)
	if err != nil {
		return fmt.Errorf("encode credential username: %w", err)
	}

	cred := windowsCredential{
		Type:               credTypeGeneric,
		TargetName:         targetPtr,
		CredentialBlobSize: uint32(len(blob)),
		CredentialBlob:     &blob[0],
		Persist:            credPersistLocalMachine,
		UserName:           userPtr,
	}
	r1, _, callErr := syscall.SyscallN(procCredWriteW.Addr(), uintptr(unsafe.Pointer(&cred)), 0)
	runtime.KeepAlive(targetPtr)
	runtime.KeepAlive(userPtr)
	runtime.KeepAlive(blob)
	runtime.KeepAlive(&cred)
	if r1 == 0 {
		return fmt.Errorf("CredWriteW: %w", callErr)
	}
	return nil
}

func (windowsCredentialBackend) Delete(service, account string) error {
	if err := procCredDeleteW.Find(); err != nil {
		return fmt.Errorf("advapi32 CredDeleteW unavailable: %w", err)
	}
	targetPtr, err := syscall.UTF16PtrFromString(service + ":" + account)
	if err != nil {
		return fmt.Errorf("encode credential target: %w", err)
	}
	r1, _, callErr := syscall.SyscallN(
		procCredDeleteW.Addr(),
		uintptr(unsafe.Pointer(targetPtr)),
		credTypeGeneric,
		0,
	)
	runtime.KeepAlive(targetPtr)
	if r1 == 0 {
		if errors.Is(callErr, winErrNotFound) {
			return nil
		}
		return fmt.Errorf("CredDeleteW: %w", callErr)
	}
	return nil
}
