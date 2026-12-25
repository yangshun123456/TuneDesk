//go:build !darwin && !windows

package sysmon

import "runtime"

func readSnapshot(_ string) (Snapshot, error) {
	return Snapshot{
		Arch:     runtime.GOARCH,
		ChipName: runtime.GOARCH,
	}, nil
}
