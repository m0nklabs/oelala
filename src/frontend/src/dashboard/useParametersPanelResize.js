/**
 * useParametersPanelResize — drag/keyboard resizing for the Dashboard Parameters panel.
 *
 * The width preference lives in localStorage (`oelala_parameters_panel_width`) and is
 * clamped to 320px..720px, never wider than 60% of the viewport. The raw preference is
 * kept when the viewport shrinks, so widening the window again restores the width the
 * user chose instead of overwriting it with the clamped value.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

export const PARAMETERS_PANEL_DEFAULT_WIDTH = 480
export const PARAMETERS_PANEL_MIN_WIDTH = 320
export const PARAMETERS_PANEL_MAX_WIDTH = 720
export const PARAMETERS_PANEL_MAX_VIEWPORT_FRACTION = 0.6
export const PARAMETERS_PANEL_KEYBOARD_STEP = 16
export const PARAMETERS_PANEL_KEYBOARD_LARGE_STEP = 64
export const PARAMETERS_PANEL_STORAGE_KEY = 'oelala_parameters_panel_width'

const FALLBACK_VIEWPORT_WIDTH = 1280

function resolveStorage(storage) {
  if (storage) return storage
  try {
    return window.localStorage
  } catch {
    return null
  }
}

export function readStoredPanelWidth(storage) {
  const store = resolveStorage(storage)
  if (!store) return PARAMETERS_PANEL_DEFAULT_WIDTH
  try {
    const parsed = Number.parseInt(store.getItem(PARAMETERS_PANEL_STORAGE_KEY) ?? '', 10)
    return Number.isFinite(parsed) && parsed > 0 ? parsed : PARAMETERS_PANEL_DEFAULT_WIDTH
  } catch {
    return PARAMETERS_PANEL_DEFAULT_WIDTH
  }
}

export function persistPanelWidth(width, storage) {
  const store = resolveStorage(storage)
  if (!store) return
  try {
    store.setItem(PARAMETERS_PANEL_STORAGE_KEY, String(Math.round(width)))
  } catch {
    // Storage blocked or full: the in-memory width still applies for this session.
  }
}

export function getMaxPanelWidth(viewportWidth) {
  const viewport = Number.isFinite(viewportWidth) && viewportWidth > 0
    ? viewportWidth
    : FALLBACK_VIEWPORT_WIDTH
  const viewportCap = Math.floor(viewport * PARAMETERS_PANEL_MAX_VIEWPORT_FRACTION)
  return Math.max(
    PARAMETERS_PANEL_MIN_WIDTH,
    Math.min(PARAMETERS_PANEL_MAX_WIDTH, viewportCap),
  )
}

export function clampPanelWidth(width, viewportWidth) {
  const numeric = Number.isFinite(width) ? width : PARAMETERS_PANEL_DEFAULT_WIDTH
  const maxWidth = getMaxPanelWidth(viewportWidth)
  return Math.min(maxWidth, Math.max(PARAMETERS_PANEL_MIN_WIDTH, Math.round(numeric)))
}

function readViewportWidth() {
  if (typeof window === 'undefined') return FALLBACK_VIEWPORT_WIDTH
  return window.innerWidth > 0 ? window.innerWidth : FALLBACK_VIEWPORT_WIDTH
}

export function useParametersPanelResize() {
  const [preference, setPreference] = useState(readStoredPanelWidth)
  const [viewportWidth, setViewportWidth] = useState(readViewportWidth)
  const [isResizing, setIsResizing] = useState(false)
  const dragCleanupRef = useRef(null)

  const maxPanelWidth = getMaxPanelWidth(viewportWidth)
  const panelWidth = clampPanelWidth(preference, viewportWidth)

  useEffect(() => {
    const handleViewportResize = () => setViewportWidth(readViewportWidth())
    window.addEventListener('resize', handleViewportResize)
    return () => window.removeEventListener('resize', handleViewportResize)
  }, [])

  // Remove any active drag listeners if the workspace unmounts mid-drag.
  useEffect(() => () => {
    dragCleanupRef.current?.()
  }, [])

  const commitPanelWidth = useCallback((width, { persist = true } = {}) => {
    const next = clampPanelWidth(width, viewportWidth)
    setPreference(next)
    if (persist) persistPanelWidth(next)
    return next
  }, [viewportWidth])

  const startResize = useCallback((event) => {
    if (event.button !== undefined && event.button !== 0) return
    dragCleanupRef.current?.()

    try {
      event.currentTarget?.setPointerCapture?.(event.pointerId)
    } catch {
      // jsdom and older browsers: the window listeners track the drag instead.
    }

    const startX = event.clientX ?? 0
    const startWidth = panelWidth
    let latestWidth = startWidth
    let pendingWidth = null
    let frameId = null

    const flushPendingWidth = () => {
      frameId = null
      if (pendingWidth === null) return
      setPreference(pendingWidth)
      pendingWidth = null
    }
    const handlePointerMove = (moveEvent) => {
      const next = clampPanelWidth(
        startWidth + ((moveEvent.clientX ?? startX) - startX),
        viewportWidth,
      )
      if (next === latestWidth) return
      latestWidth = next
      pendingWidth = next
      if (frameId === null) frameId = requestAnimationFrame(flushPendingWidth)
    }
    const cleanup = () => {
      if (frameId !== null) {
        cancelAnimationFrame(frameId)
        frameId = null
      }
      pendingWidth = null
      window.removeEventListener('pointermove', handlePointerMove)
      window.removeEventListener('pointerup', handlePointerEnd)
      window.removeEventListener('pointercancel', handlePointerEnd)
      window.removeEventListener('keydown', handleDragKeyDown)
      document.body.classList.remove('parameters-panel-resizing')
      dragCleanupRef.current = null
      setIsResizing(false)
    }
    const handlePointerEnd = () => {
      // A plain click or a drag returned to its start must leave the raw stored
      // preference intact; only a real width change is committed.
      if (latestWidth !== startWidth) {
        setPreference(latestWidth)
        persistPanelWidth(latestWidth)
      } else {
        setPreference(preference)
      }
      cleanup()
    }
    const handleDragKeyDown = (keyEvent) => {
      if (keyEvent.key !== 'Escape') return
      setPreference(preference)
      cleanup()
    }

    window.addEventListener('pointermove', handlePointerMove)
    window.addEventListener('pointerup', handlePointerEnd)
    window.addEventListener('pointercancel', handlePointerEnd)
    window.addEventListener('keydown', handleDragKeyDown)
    document.body.classList.add('parameters-panel-resizing')
    setIsResizing(true)
    dragCleanupRef.current = cleanup
  }, [panelWidth, viewportWidth, preference])

  const resetPanelWidth = useCallback(() => {
    setPreference(PARAMETERS_PANEL_DEFAULT_WIDTH)
    persistPanelWidth(PARAMETERS_PANEL_DEFAULT_WIDTH)
  }, [])

  const handleResizeKeyDown = useCallback((event) => {
    if (event.key === 'Enter') {
      event.preventDefault()
      resetPanelWidth()
      return
    }
    const step = event.shiftKey
      ? PARAMETERS_PANEL_KEYBOARD_LARGE_STEP
      : PARAMETERS_PANEL_KEYBOARD_STEP
    let next
    switch (event.key) {
      case 'ArrowLeft':
        next = panelWidth - step
        break
      case 'ArrowRight':
        next = panelWidth + step
        break
      case 'Home':
        next = PARAMETERS_PANEL_MIN_WIDTH
        break
      case 'End':
        next = maxPanelWidth
        break
      default:
        return
    }
    event.preventDefault()
    const clamped = clampPanelWidth(next, viewportWidth)
    if (clamped !== panelWidth) commitPanelWidth(clamped)
  }, [panelWidth, maxPanelWidth, commitPanelWidth, viewportWidth, resetPanelWidth])

  return {
    panelWidth,
    minPanelWidth: PARAMETERS_PANEL_MIN_WIDTH,
    maxPanelWidth,
    isResizing,
    startResize,
    handleResizeKeyDown,
    resetPanelWidth,
  }
}
