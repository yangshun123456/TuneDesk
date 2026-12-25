//go:build darwin

package sysmon

import (
	"fmt"
	"os/exec"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"syscall"
)

var (
	rePageSize   = regexp.MustCompile(`page size of (\d+) bytes`)
	reActive     = regexp.MustCompile(`(?m)^Pages active:\s+(\d+)\.`)
	reWired      = regexp.MustCompile(`(?m)^Pages wired down:\s+(\d+)\.`)
	reCompressor = regexp.MustCompile(`(?m)^Pages occupied by compressor:\s+(\d+)\.`)
)

func readSnapshot(diskPath string) (Snapshot, error) {
	if strings.TrimSpace(diskPath) == "" {
		diskPath = "/"
	}

	snap := Snapshot{
		Arch:      runtime.GOARCH,
		ChipName:  readChipName(),
		OSVersion: readOSVersion(),
	}

	totalMem, err := readTotalMemBytes()
	if err != nil {
		return Snapshot{}, err
	}
	snap.TotalMemBytes = totalMem

	if usedMem, err := readUsedMemBytes(); err == nil {
		if snap.TotalMemBytes > 0 && usedMem > snap.TotalMemBytes {
			usedMem = snap.TotalMemBytes
		}
		snap.UsedMemBytes = usedMem
	}

	var st syscall.Statfs_t
	if err := syscall.Statfs(diskPath, &st); err != nil {
		return Snapshot{}, fmt.Errorf("statfs %q: %w", diskPath, err)
	}
	blockSize := uint64(st.Bsize)
	snap.TotalDiskBytes = st.Blocks * blockSize
	snap.FreeDiskBytes = st.Bavail * blockSize
	return snap, nil
}

func readTotalMemBytes() (uint64, error) {
	out, err := exec.Command("sysctl", "-n", "hw.memsize").Output()
	if err != nil {
		return 0, fmt.Errorf("sysctl hw.memsize: %w", err)
	}
	val, err := strconv.ParseUint(strings.TrimSpace(string(out)), 10, 64)
	if err != nil {
		return 0, fmt.Errorf("parse hw.memsize %q: %w", strings.TrimSpace(string(out)), err)
	}
	return val, nil
}

func readChipName() string {
	out, err := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output()
	if err == nil {
		if name := strings.TrimSpace(string(out)); name != "" {
			return name
		}
	}
	return runtime.GOARCH
}

func readOSVersion() string {
	out, err := exec.Command("sw_vers", "-productVersion").Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func readUsedMemBytes() (uint64, error) {
	out, err := exec.Command("vm_stat").Output()
	if err != nil {
		return 0, fmt.Errorf("vm_stat: %w", err)
	}
	return parseVMStat(string(out))
}

func parseVMStat(output string) (uint64, error) {
	pageSize := uint64(16384)
	if m := rePageSize.FindStringSubmatch(output); len(m) == 2 {
		if parsed, err := strconv.ParseUint(m[1], 10, 64); err == nil && parsed > 0 {
			pageSize = parsed
		}
	}

	active, err1 := parsePageMetric(reActive, output)
	wired, err2 := parsePageMetric(reWired, output)
	compressor, err3 := parsePageMetric(reCompressor, output)
	if err1 != nil && err2 != nil && err3 != nil {
		return 0, fmt.Errorf("parse vm_stat metrics failed: %w", err1)
	}
	return (active + wired + compressor) * pageSize, nil
}

func parsePageMetric(re *regexp.Regexp, output string) (uint64, error) {
	m := re.FindStringSubmatch(output)
	if len(m) != 2 {
		return 0, fmt.Errorf("metric %s not found", re.String())
	}
	return strconv.ParseUint(m[1], 10, 64)
}
