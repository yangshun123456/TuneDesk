//go:build windows

package sysmon

import (
	"encoding/binary"
	"fmt"
	"os"
	"runtime"
	"strings"
	"syscall"
	"unsafe"
)

var (
	modKernel32              = syscall.NewLazyDLL("kernel32.dll")
	procGlobalMemoryStatusEx = modKernel32.NewProc("GlobalMemoryStatusEx")
	procGetDiskFreeSpaceExW  = modKernel32.NewProc("GetDiskFreeSpaceExW")

	modNtdll          = syscall.NewLazyDLL("ntdll.dll")
	procRtlGetVersion = modNtdll.NewProc("RtlGetVersion")
)

type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

type osVersionInfoW struct {
	OSVersionInfoSize uint32
	MajorVersion      uint32
	MinorVersion      uint32
	BuildNumber       uint32
	PlatformId        uint32
	CSDVersion        [128]uint16
}

func readSnapshot(diskPath string) (Snapshot, error) {
	targetDisk := normalizeWindowsDiskPath(diskPath)

	snap := Snapshot{
		Arch:      runtime.GOARCH,
		ChipName:  readChipName(),
		OSVersion: readOSVersion(),
	}

	totalMem, usedMem, err := readMemoryStatus()
	if err != nil {
		return Snapshot{}, err
	}
	snap.TotalMemBytes = totalMem
	snap.UsedMemBytes = usedMem

	freeDisk, totalDisk, err := readDiskSpace(targetDisk)
	if err != nil {
		return Snapshot{}, err
	}
	snap.FreeDiskBytes = freeDisk
	snap.TotalDiskBytes = totalDisk
	return snap, nil
}

func normalizeWindowsDiskPath(diskPath string) string {
	trimmed := strings.TrimSpace(diskPath)
	if trimmed == "" {
		sysDrive := strings.TrimSpace(os.Getenv("SystemDrive"))
		if sysDrive == "" {
			return `C:\`
		}
		if strings.HasSuffix(sysDrive, `\`) {
			return sysDrive
		}
		return sysDrive + `\`
	}
	if len(trimmed) == 2 && trimmed[1] == ':' {
		return trimmed + `\`
	}
	return trimmed
}

func readMemoryStatus() (total, used uint64, err error) {
	var status memoryStatusEx
	status.Length = uint32(unsafe.Sizeof(status))

	if err := procGlobalMemoryStatusEx.Find(); err != nil {
		return 0, 0, fmt.Errorf("find GlobalMemoryStatusEx: %w", err)
	}
	r1, _, callErr := syscall.SyscallN(procGlobalMemoryStatusEx.Addr(), uintptr(unsafe.Pointer(&status)))
	if r1 == 0 {
		return 0, 0, fmt.Errorf("GlobalMemoryStatusEx: %w", callErr)
	}

	total = status.TotalPhys
	if status.AvailPhys < total {
		used = total - status.AvailPhys
	}
	return total, used, nil
}

func readDiskSpace(diskPath string) (freeBytes, totalBytes uint64, err error) {
	dirPtr, err := syscall.UTF16PtrFromString(diskPath)
	if err != nil {
		return 0, 0, fmt.Errorf("utf16 path %q: %w", diskPath, err)
	}

	var freeAvail, total, totalFree uint64
	if err := procGetDiskFreeSpaceExW.Find(); err != nil {
		return 0, 0, fmt.Errorf("find GetDiskFreeSpaceExW: %w", err)
	}
	r1, _, callErr := syscall.SyscallN(
		procGetDiskFreeSpaceExW.Addr(),
		uintptr(unsafe.Pointer(dirPtr)),
		uintptr(unsafe.Pointer(&freeAvail)),
		uintptr(unsafe.Pointer(&total)),
		uintptr(unsafe.Pointer(&totalFree)),
	)
	if r1 == 0 {
		return 0, 0, fmt.Errorf("GetDiskFreeSpaceExW %q: %w", diskPath, callErr)
	}
	return freeAvail, total, nil
}

func readOSVersion() string {
	// RtlGetVersion 不受应用清单兼容层伪装影响，可准确返回 Win10/Win11 真实 Build 号。
	if ver := readOSVersionFromRtl(); ver != "" {
		return ver
	}
	return readOSVersionFromRegistry()
}

func readOSVersionFromRtl() string {
	var info osVersionInfoW
	info.OSVersionInfoSize = uint32(unsafe.Sizeof(info))

	if err := procRtlGetVersion.Find(); err != nil {
		return ""
	}
	r1, _, _ := syscall.SyscallN(procRtlGetVersion.Addr(), uintptr(unsafe.Pointer(&info)))
	if r1 != 0 || info.MajorVersion == 0 {
		return ""
	}
	return fmt.Sprintf("%d.%d.%d", info.MajorVersion, info.MinorVersion, info.BuildNumber)
}

func readOSVersionFromRegistry() string {
	const subKey = `SOFTWARE\Microsoft\Windows NT\CurrentVersion`
	build := regQueryString(subKey, "CurrentBuildNumber")
	if build == "" {
		build = regQueryString(subKey, "CurrentBuild")
	}
	if build == "" {
		return ""
	}
	major, majorOK := regQueryUint32(subKey, "CurrentMajorVersionNumber")
	minor, minorOK := regQueryUint32(subKey, "CurrentMinorVersionNumber")
	if majorOK && minorOK {
		return fmt.Sprintf("%d.%d.%s", major, minor, build)
	}
	if curVer := regQueryString(subKey, "CurrentVersion"); curVer != "" {
		return curVer + "." + build
	}
	return build
}

func readChipName() string {
	const cpuKey = `HARDWARE\DESCRIPTION\System\CentralProcessor\0`
	if name := strings.TrimSpace(regQueryString(cpuKey, "ProcessorNameString")); name != "" {
		return name
	}
	return runtime.GOARCH
}

func regQueryString(subKey, valueName string) string {
	valType, raw, err := regQueryRaw(subKey, valueName)
	if err != nil || len(raw) == 0 {
		return ""
	}
	if valType != syscall.REG_SZ && valType != syscall.REG_EXPAND_SZ {
		return ""
	}
	u16 := make([]uint16, len(raw)/2)
	for i := range u16 {
		u16[i] = binary.LittleEndian.Uint16(raw[i*2 : i*2+2])
	}
	return strings.TrimSpace(syscall.UTF16ToString(u16))
}

func regQueryUint32(subKey, valueName string) (uint32, bool) {
	valType, raw, err := regQueryRaw(subKey, valueName)
	if err != nil || valType != syscall.REG_DWORD || len(raw) < 4 {
		return 0, false
	}
	return binary.LittleEndian.Uint32(raw[:4]), true
}

func regQueryRaw(subKey, valueName string) (uint32, []byte, error) {
	subKeyPtr, err := syscall.UTF16PtrFromString(subKey)
	if err != nil {
		return 0, nil, err
	}
	namePtr, err := syscall.UTF16PtrFromString(valueName)
	if err != nil {
		return 0, nil, err
	}

	var handle syscall.Handle
	if err := syscall.RegOpenKeyEx(syscall.HKEY_LOCAL_MACHINE, subKeyPtr, 0, syscall.KEY_READ, &handle); err != nil {
		return 0, nil, err
	}
	defer syscall.RegCloseKey(handle)

	var valType uint32
	var bufLen uint32
	if err := syscall.RegQueryValueEx(handle, namePtr, nil, &valType, nil, &bufLen); err != nil {
		return 0, nil, err
	}
	if bufLen == 0 {
		return valType, nil, nil
	}

	buf := make([]byte, bufLen)
	if err := syscall.RegQueryValueEx(handle, namePtr, nil, &valType, &buf[0], &bufLen); err != nil {
		return 0, nil, err
	}
	return valType, buf[:bufLen], nil
}
