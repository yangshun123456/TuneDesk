//go:build !windows

package env

func defaultLlamaPrefixes() []string {
	return append([]string(nil), defaultBrewPrefixes...)
}

func volumeRoot(_ string) string {
	return "/"
}
