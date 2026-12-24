package main

import "context"

const appVersion = "0.1.0"

// App 封装暴露给 Wails 前端的桌面应用控制面。
type App struct {
	ctx context.Context
}

// NewApp 创建 App 实例。
func NewApp() *App {
	return &App{}
}

// startup 在 Wails 启动时保存运行时上下文。
func (a *App) startup(ctx context.Context) {
	a.ctx = ctx
}

// AppVersion 返回当前应用版本号。
func (a *App) AppVersion() string {
	return appVersion
}
