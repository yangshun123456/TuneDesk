import { inject, type InjectionKey } from 'vue'
import type { ActiveTaskInfo } from '@/lib/wails'

export type ToastTone = 'ok' | 'info' | 'warn' | 'err'

export interface TrainIntent {
  baseModelId?: string
  datasetId?: string
  parentRunId?: string
  parentCheckpoint?: string
  runName?: string
}

export interface ExportIntent {
  baseModelId?: string
  adapterId?: string
  checkpoint?: string
}

export interface WorkbenchContext {
  notify: (message: string, tone?: ToastTone) => void
  resolveConflict: (active: ActiveTaskInfo, retry: () => Promise<void>) => void
  openTrainWith: (intent: TrainIntent) => void
  openExportWith: (intent: ExportIntent) => void
  consumeTrainIntent: () => TrainIntent | null
  consumeExportIntent: () => ExportIntent | null
  openOnboarding: () => void
}

export const WORKBENCH_KEY: InjectionKey<WorkbenchContext> = Symbol('workbench')

export function useWorkbench(): WorkbenchContext {
  const ctx = inject(WORKBENCH_KEY)
  if (!ctx) {
    throw new Error('useWorkbench 必须在 App 根组件内调用')
  }
  return ctx
}
