package main

import "testing"

func TestAppVersion(t *testing.T) {
	app := NewApp()
	if got := app.AppVersion(); got != "0.1.0" {
		t.Fatalf("AppVersion() = %q, want %q", got, "0.1.0")
	}
}
