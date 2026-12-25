import { defineStore } from 'pinia'
import { computed, ref } from 'vue'
import {
  FrontendError,
  isWailsAvailable,
  parseAppError,
  wailsApi,
  type BackfillResult,
  type ImportDocResult,
  type KBBase,
  type KBDocument,
  type SearchResult,
} from '@/lib/wails'

export const useKBStore = defineStore('kb', () => {
  const bases = ref<KBBase[]>([])
  const selectedBaseId = ref('')
  const documents = ref<KBDocument[]>([])
  const searchResult = ref<SearchResult | null>(null)
  const loading = ref(false)
  const importing = ref(false)
  const backfilling = ref(false)
  const searching = ref(false)
  const error = ref<FrontendError | null>(null)

  let activeLoads = 0
  let basesToken = 0
  let docsToken = 0
  let searchToken = 0

  const selectedBase = computed<KBBase | null>(
    () => bases.value.find((item) => item.id === selectedBaseId.value) ?? null,
  )

  function beginLoad(): void {
    activeLoads++
    loading.value = true
  }

  function endLoad(): void {
    activeLoads = Math.max(0, activeLoads - 1)
    loading.value = activeLoads > 0
  }

  function clearError(): void {
    error.value = null
  }

  function setError(err: unknown): void {
    error.value = new FrontendError(parseAppError(err))
  }

  function clearSearch(): void {
    searchToken++
    searchResult.value = null
    searching.value = false
  }

  async function loadDocuments(kbId: string): Promise<KBDocument[]> {
    const cleanId = kbId.trim()
    const myToken = ++docsToken
    if (!cleanId || !isWailsAvailable()) {
      if (selectedBaseId.value === cleanId || !cleanId) {
        documents.value = []
      }
      return []
    }

    beginLoad()
    try {
      const list = await wailsApi.kb.listDocuments(cleanId)
      if (myToken !== docsToken || selectedBaseId.value !== cleanId) {
        return []
      }
      documents.value = list
      return list
    } catch (err) {
      if (myToken === docsToken && selectedBaseId.value === cleanId) {
        setError(err)
      }
      return []
    } finally {
      endLoad()
    }
  }

  async function loadBases(): Promise<KBBase[]> {
    if (!isWailsAvailable()) return []
    const myToken = ++basesToken
    beginLoad()
    clearError()
    try {
      const list = await wailsApi.kb.listBases()
      if (myToken !== basesToken) {
        return bases.value
      }
      const prevSelectedId = selectedBaseId.value
      bases.value = list
      let nextSelectedId = prevSelectedId
      if (!nextSelectedId && list.length > 0) {
        nextSelectedId = list[0].id
      } else if (nextSelectedId && !list.some((item) => item.id === nextSelectedId)) {
        nextSelectedId = list[0]?.id ?? ''
      }

      if (nextSelectedId !== prevSelectedId) {
        selectedBaseId.value = nextSelectedId
        documents.value = []
        clearSearch()
        if (nextSelectedId) {
          void loadDocuments(nextSelectedId)
        } else {
          docsToken++
        }
      }
      return list
    } catch (err) {
      if (myToken === basesToken) {
        setError(err)
      }
      return []
    } finally {
      endLoad()
    }
  }

  async function selectBase(kbId: string): Promise<void> {
    const cleanId = kbId.trim()
    if (selectedBaseId.value !== cleanId) {
      selectedBaseId.value = cleanId
      documents.value = []
      clearSearch()
    }
    if (!cleanId) {
      docsToken++
      documents.value = []
      return
    }
    await loadDocuments(cleanId)
  }

  async function createBase(
    name: string,
    description = '',
    chunkSize = 0,
    chunkOverlap = 0,
  ): Promise<KBBase | null> {
    clearError()
    try {
      const created = await wailsApi.kb.createBase(name, description, chunkSize, chunkOverlap)
      selectedBaseId.value = created.id
      documents.value = []
      docsToken++
      clearSearch()
      await loadBases()
      return created
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function renameBase(
    id: string,
    name: string,
    description = '',
  ): Promise<KBBase | null> {
    clearError()
    try {
      const updated = await wailsApi.kb.renameBase(id, name, description)
      await loadBases()
      return updated
    } catch (err) {
      setError(err)
      return null
    }
  }

  async function deleteBase(id: string): Promise<boolean> {
    clearError()
    try {
      await wailsApi.kb.deleteBase(id)
      await loadBases()
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function importDocuments(
    kbId: string,
    filePaths: string[],
  ): Promise<ImportDocResult | null> {
    const cleanId = kbId.trim()
    if (!cleanId || filePaths.length === 0) return null
    importing.value = true
    clearError()
    try {
      const res = await wailsApi.kb.importDocuments(cleanId, filePaths)
      await loadBases()
      if (selectedBaseId.value === cleanId) {
        await loadDocuments(cleanId)
      }
      return res
    } catch (err) {
      setError(err)
      return null
    } finally {
      importing.value = false
    }
  }

  async function deleteDocument(docId: string): Promise<boolean> {
    clearError()
    const targetBaseId = selectedBaseId.value
    try {
      await wailsApi.kb.deleteDocument(docId)
      await loadBases()
      if (targetBaseId && selectedBaseId.value === targetBaseId) {
        await loadDocuments(targetBaseId)
      }
      return true
    } catch (err) {
      setError(err)
      return false
    }
  }

  async function backfillEmbeddings(kbId: string): Promise<BackfillResult | null> {
    const cleanId = kbId.trim()
    if (!cleanId) return null
    backfilling.value = true
    clearError()
    try {
      const res = await wailsApi.kb.backfillEmbeddings(cleanId)
      await loadBases()
      if (selectedBaseId.value === cleanId) {
        await loadDocuments(cleanId)
      }
      return res
    } catch (err) {
      setError(err)
      return null
    } finally {
      backfilling.value = false
    }
  }

  async function search(kbId: string, query: string, topK = 4): Promise<SearchResult | null> {
    const cleanId = kbId.trim()
    const cleanQuery = query.trim()
    const myToken = ++searchToken
    if (!cleanId || !cleanQuery) {
      searchResult.value = null
      searching.value = false
      return null
    }
    searching.value = true
    clearError()
    try {
      const res = await wailsApi.kb.search(cleanId, cleanQuery, topK)
      if (myToken !== searchToken) {
        return null
      }
      if (!selectedBaseId.value || selectedBaseId.value === cleanId) {
        searchResult.value = res
      }
      return res
    } catch (err) {
      if (myToken === searchToken) {
        setError(err)
      }
      return null
    } finally {
      if (myToken === searchToken) {
        searching.value = false
      }
    }
  }

  return {
    bases,
    selectedBaseId,
    selectedBase,
    documents,
    searchResult,
    loading,
    importing,
    backfilling,
    searching,
    error,
    loadBases,
    selectBase,
    createBase,
    renameBase,
    deleteBase,
    loadDocuments,
    importDocuments,
    deleteDocument,
    backfillEmbeddings,
    search,
    clearSearch,
    clearError,
  }
})
