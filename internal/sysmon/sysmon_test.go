//go:build darwin

package sysmon

import (
	"runtime"
	"testing"
)

func TestReadLocalSnapshot(t *testing.T) {
	snap, err := Read(t.TempDir())
	if err != nil {
		t.Fatalf("Read failed: %v", err)
	}
	if snap.Arch != "arm64" {
		t.Fatalf("Arch = %q, want arm64 (runtime=%s)", snap.Arch, runtime.GOARCH)
	}
	if snap.TotalMemBytes == 0 {
		t.Fatalf("TotalMemBytes = 0, want > 0")
	}
	if snap.UsedMemBytes > snap.TotalMemBytes {
		t.Fatalf("UsedMemBytes (%d) > TotalMemBytes (%d)", snap.UsedMemBytes, snap.TotalMemBytes)
	}
	if snap.FreeDiskBytes == 0 {
		t.Fatalf("FreeDiskBytes = 0, want > 0")
	}
	if snap.TotalDiskBytes < snap.FreeDiskBytes {
		t.Fatalf("TotalDiskBytes (%d) < FreeDiskBytes (%d)", snap.TotalDiskBytes, snap.FreeDiskBytes)
	}
	if snap.ChipName == "" {
		t.Fatalf("ChipName must not be empty")
	}
}

func TestParseVMStat(t *testing.T) {
	sample := `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               12345.
Pages active:                            200000.
Pages inactive:                          150000.
Pages speculative:                         5000.
Pages throttled:                              0.
Pages wired down:                        100000.
Pages purgeable:                          20000.
"Translation faults":                 123456789.
Pages occupied by compressor:             50000.
`
	used, err := parseVMStat(sample)
	if err != nil {
		t.Fatalf("parseVMStat failed: %v", err)
	}
	want := uint64(200000+100000+50000) * 16384
	if used != want {
		t.Fatalf("used = %d, want %d", used, want)
	}
}
