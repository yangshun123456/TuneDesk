package sysmon

// Snapshot 表示当前设备的硬件架构、内存、磁盘空间与操作系统版本快照。
type Snapshot struct {
	Arch           string `json:"arch"`
	TotalMemBytes  uint64 `json:"total_mem_bytes"`
	UsedMemBytes   uint64 `json:"used_mem_bytes"`
	FreeDiskBytes  uint64 `json:"free_disk_bytes"`
	TotalDiskBytes uint64 `json:"total_disk_bytes"`
	ChipName       string `json:"chip_name"`
	OSVersion      string `json:"os_version"`
}

// Read 采集当前架构、处理器名称、系统版本、内存及指定路径所在卷的磁盘占用信息。
func Read(diskPath string) (Snapshot, error) {
	return readSnapshot(diskPath)
}
