<script setup lang="ts">
import { Cpu } from 'lucide-vue-next'
</script>

<template>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <Cpu :size="18" class="brand-icon" />
        <span class="brand-name">MLX 工作台</span>
      </div>
      <div class="sidebar-note">正在初始化模块框架…</div>
    </aside>
    <main class="workspace">
      <header class="topbar">
        <span class="topbar-title">工作台</span>
        <span class="topbar-version tabular-nums">v0.1.0</span>
      </header>
      <section class="canvas">
        <div class="placeholder-card">
          <h1>MLX 工作台</h1>
          <p>Apple Silicon 本地大模型微调与导出桌面端</p>
        </div>
      </section>
    </main>
  </div>
</template>

<style scoped>
.app-shell {
  display: flex;
  height: 100%;
  background: var(--bg-canvas);
}

.sidebar {
  width: var(--sidebar-width);
  flex-shrink: 0;
  display: flex;
  flex-direction: column;
  padding: 44px 14px 14px;
  background: var(--bg-sidebar);
  border-right: 1px solid var(--border-default);
}

.brand {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 8px;
  color: var(--text-primary);
  font-weight: 600;
  font-size: 15px;
}

.brand-icon {
  color: var(--accent);
}

.sidebar-note {
  margin-top: 12px;
  padding: 8px;
  font-size: 12px;
  color: var(--text-secondary);
}

.workspace {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
}

.topbar {
  height: 52px;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 20px;
  background: var(--bg-topbar);
  border-bottom: 1px solid var(--border-default);
}

.topbar-title {
  font-size: 15px;
  font-weight: 600;
}

.topbar-version {
  padding: 2px 8px;
  border-radius: var(--radius-control);
  background: var(--accent-soft);
  color: var(--accent-text);
  font-size: 12px;
  font-weight: 500;
}

.canvas {
  flex: 1;
  padding: 24px;
  background: var(--bg-canvas);
}

.placeholder-card {
  max-width: 520px;
  padding: 20px 24px;
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  border-radius: var(--radius-panel);
}

.placeholder-card h1 {
  margin: 0 0 6px;
  font-size: 18px;
  color: var(--text-primary);
}

.placeholder-card p {
  margin: 0;
  color: var(--text-secondary);
}
</style>
