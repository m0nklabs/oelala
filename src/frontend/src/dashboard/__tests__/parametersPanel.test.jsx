/** Resizable Parameters panel: ARIA separator, drag/keyboard width, clamping and persistence. */
import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

vi.mock('../Sidebar', () => ({ default: () => null }))
vi.mock('../OutputPanel', () => ({ default: () => null }))
vi.mock('../QueueIndicator', () => ({ default: () => null }))
vi.mock('../../components/UserMenu', () => ({ default: () => null }))
vi.mock('../../components/Footer', () => ({ default: () => null }))
vi.mock('../../components/LegalModal', () => ({ default: () => null }))
vi.mock('../../components/LoginModal', () => ({ default: () => null }))
vi.mock('../../components/LogViewer', () => ({ default: () => null }))
vi.mock('../tools/ImageToVideoTool', () => ({
  default: () => <div data-testid="image-to-video-tool" />,
}))
vi.mock('../tools/MyMediaTool', () => ({
  default: () => <div data-testid="media-stub" />,
}))
vi.mock('../../contexts/NSFWContext', () => ({
  useNSFW: () => ({ nsfwEnabled: false, setNsfwEnabled: vi.fn() }),
}))
vi.mock('../../contexts/AuthContext', () => ({
  useAuth: () => ({
    user: null,
    isAdult: false,
    showLoginModal: false,
    loginModalMessage: null,
    closeLoginModal: vi.fn(),
  }),
}))
vi.mock('../../contexts/CreditsContext', () => ({
  useCredits: () => ({
    purchaseSuccess: false,
    purchaseCancelled: false,
    clearPurchaseSuccess: vi.fn(),
    clearPurchaseCancelled: vi.fn(),
  }),
}))

import Dashboard from '../Dashboard'
import {
  PARAMETERS_PANEL_DEFAULT_WIDTH,
  PARAMETERS_PANEL_MAX_WIDTH,
  PARAMETERS_PANEL_MIN_WIDTH,
  PARAMETERS_PANEL_STORAGE_KEY,
  clampPanelWidth,
  getMaxPanelWidth,
  persistPanelWidth,
  readStoredPanelWidth,
} from '../useParametersPanelResize'

const fetchMock = vi.fn()

const setViewportWidth = (width) => {
  Object.defineProperty(window, 'innerWidth', { configurable: true, writable: true, value: width })
  fireEvent(window, new Event('resize'))
}

const renderDashboard = async () => {
  const view = render(<Dashboard />)
  await waitFor(() => {
    expect(screen.getByTestId('image-to-video-tool')).toBeInTheDocument()
    expect(screen.getByTestId('media-stub')).toBeInTheDocument()
  })
  return view
}

const getSeparator = () => screen.getByRole('separator', { name: /resize parameters panel/i })
const getPanel = () => document.getElementById('parameters-panel')
const panelWidthStyle = (panel) => panel.style.getPropertyValue('--parameters-panel-width')

beforeEach(() => {
  localStorage.clear()
  document.body.className = ''
  fetchMock.mockReset()
  fetchMock.mockResolvedValue({
    ok: true,
    json: async () => ({ status: 'healthy', version: '1.0.9', comfyui_available: false }),
  })
  vi.stubGlobal('fetch', fetchMock)
  Object.defineProperty(window, 'innerWidth', { configurable: true, writable: true, value: 1440 })
})

afterEach(() => {
  vi.unstubAllGlobals()
  document.body.className = ''
  Object.defineProperty(window, 'innerWidth', { configurable: true, writable: true, value: 1024 })
})

describe('parameters panel width helpers', () => {
  it('caps the width at 720px or 60% of the viewport, whichever is smaller', () => {
    expect(PARAMETERS_PANEL_STORAGE_KEY).toBe('oelala_parameters_panel_width')
    expect(getMaxPanelWidth(769)).toBe(461)
    expect(getMaxPanelWidth(1024)).toBe(614)
    expect(getMaxPanelWidth(1280)).toBe(PARAMETERS_PANEL_MAX_WIDTH)
    expect(getMaxPanelWidth(1920)).toBe(PARAMETERS_PANEL_MAX_WIDTH)
    expect(getMaxPanelWidth(400)).toBe(PARAMETERS_PANEL_MIN_WIDTH)
  })

  it('clamps widths into the 320..720 and viewport bounds', () => {
    expect(clampPanelWidth(200, 1440)).toBe(PARAMETERS_PANEL_MIN_WIDTH)
    expect(clampPanelWidth(900, 1440)).toBe(PARAMETERS_PANEL_MAX_WIDTH)
    expect(clampPanelWidth(620, 1000)).toBe(600)
    expect(clampPanelWidth(500.4, 1440)).toBe(500)
    expect(clampPanelWidth(500, 400)).toBe(PARAMETERS_PANEL_MIN_WIDTH)
    expect(clampPanelWidth(Number.NaN, 1440)).toBe(PARAMETERS_PANEL_DEFAULT_WIDTH)
  })

  it('reads and writes the localStorage preference, falling back on corrupt values', () => {
    expect(readStoredPanelWidth()).toBe(PARAMETERS_PANEL_DEFAULT_WIDTH)
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '620')
    expect(readStoredPanelWidth()).toBe(620)
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, 'not-a-number')
    expect(readStoredPanelWidth()).toBe(PARAMETERS_PANEL_DEFAULT_WIDTH)
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '-50')
    expect(readStoredPanelWidth()).toBe(PARAMETERS_PANEL_DEFAULT_WIDTH)
    persistPanelWidth(611.6)
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('612')
  })

  it('survives a blocked storage implementation', () => {
    const blocked = {
      getItem: () => { throw new Error('blocked') },
      setItem: () => { throw new Error('blocked') },
    }
    expect(readStoredPanelWidth(blocked)).toBe(PARAMETERS_PANEL_DEFAULT_WIDTH)
    expect(() => persistPanelWidth(500, blocked)).not.toThrow()
  })
})

describe('Dashboard Parameters panel resize', () => {
  it('renders a focusable vertical separator between the panel and the output', async () => {
    await renderDashboard()
    const separator = getSeparator()
    const panel = getPanel()

    expect(separator.getAttribute('aria-orientation')).toBe('vertical')
    expect(separator.getAttribute('aria-valuenow')).toBe('480')
    expect(separator.getAttribute('aria-valuemin')).toBe(String(PARAMETERS_PANEL_MIN_WIDTH))
    expect(separator.getAttribute('aria-valuemax')).toBe(String(PARAMETERS_PANEL_MAX_WIDTH))
    expect(separator.getAttribute('aria-controls')).toBe('parameters-panel')
    expect(separator.tabIndex).toBe(0)

    expect(panelWidthStyle(panel)).toBe('480px')
    expect(panel.nextElementSibling).toBe(separator)
    expect(separator.nextElementSibling.classList.contains('output-panel')).toBe(true)
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBeNull()
  })

  it('drags the panel wider and narrower, clamps, and persists on release', async () => {
    await renderDashboard()
    const separator = getSeparator()

    fireEvent.pointerDown(separator, { button: 0, pointerId: 1, clientX: 500 })
    expect(document.body.classList.contains('parameters-panel-resizing')).toBe(true)
    expect(getPanel().classList.contains('resizing')).toBe(true)

    fireEvent.pointerMove(window, { clientX: 560 })
    await waitFor(() => expect(separator.getAttribute('aria-valuenow')).toBe('540'))
    expect(panelWidthStyle(getPanel())).toBe('540px')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBeNull()

    fireEvent.pointerMove(window, { clientX: 1000 })
    await waitFor(() => expect(separator.getAttribute('aria-valuenow')).toBe('720'))

    fireEvent.pointerMove(window, { clientX: 100 })
    await waitFor(() => expect(separator.getAttribute('aria-valuenow')).toBe('320'))

    fireEvent.pointerMove(window, { clientX: 370 })
    fireEvent.pointerUp(window, { clientX: 370 })

    expect(separator.getAttribute('aria-valuenow')).toBe('350')
    expect(panelWidthStyle(getPanel())).toBe('350px')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('350')
    expect(document.body.classList.contains('parameters-panel-resizing')).toBe(false)
    expect(getPanel().classList.contains('resizing')).toBe(false)
  })

  it('ignores non-primary pointer buttons', async () => {
    await renderDashboard()
    const separator = getSeparator()

    fireEvent.pointerDown(separator, { button: 2, pointerId: 1, clientX: 500 })
    fireEvent.pointerMove(window, { clientX: 600 })

    expect(separator.getAttribute('aria-valuenow')).toBe('480')
    expect(document.body.classList.contains('parameters-panel-resizing')).toBe(false)
  })

  it('cancels a drag with Escape without persisting the transient width', async () => {
    await renderDashboard()
    const separator = getSeparator()

    fireEvent.pointerDown(separator, { button: 0, pointerId: 1, clientX: 500 })
    fireEvent.pointerMove(window, { clientX: 580 })
    await waitFor(() => expect(separator.getAttribute('aria-valuenow')).toBe('560'))

    fireEvent.keyDown(window, { key: 'Escape' })

    expect(separator.getAttribute('aria-valuenow')).toBe('480')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBeNull()
    expect(document.body.classList.contains('parameters-panel-resizing')).toBe(false)
  })

  it('resizes with arrow keys, Shift, Home/End and resets with Enter', async () => {
    await renderDashboard()
    const separator = getSeparator()

    fireEvent.keyDown(separator, { key: 'ArrowRight' })
    expect(separator.getAttribute('aria-valuenow')).toBe('496')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('496')

    fireEvent.keyDown(separator, { key: 'ArrowRight', shiftKey: true })
    expect(separator.getAttribute('aria-valuenow')).toBe('560')

    fireEvent.keyDown(separator, { key: 'ArrowLeft' })
    expect(separator.getAttribute('aria-valuenow')).toBe('544')

    fireEvent.keyDown(separator, { key: 'Home' })
    expect(separator.getAttribute('aria-valuenow')).toBe('320')

    fireEvent.keyDown(separator, { key: 'ArrowLeft' })
    expect(separator.getAttribute('aria-valuenow')).toBe('320')

    fireEvent.keyDown(separator, { key: 'End' })
    expect(separator.getAttribute('aria-valuenow')).toBe('720')

    fireEvent.keyDown(separator, { key: 'Enter' })
    expect(separator.getAttribute('aria-valuenow')).toBe('480')
    expect(panelWidthStyle(getPanel())).toBe('480px')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('480')
  })

  it('resets to the default width on double-click and persists it', async () => {
    await renderDashboard()
    const separator = getSeparator()

    fireEvent.keyDown(separator, { key: 'ArrowRight', shiftKey: true })
    expect(separator.getAttribute('aria-valuenow')).toBe('544')

    fireEvent.doubleClick(separator)

    expect(separator.getAttribute('aria-valuenow')).toBe('480')
    expect(panelWidthStyle(getPanel())).toBe('480px')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('480')
  })

  it('stores the raw default width when Enter resets a viewport-capped width', async () => {
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '700')
    Object.defineProperty(window, 'innerWidth', { configurable: true, writable: true, value: 780 })
    await renderDashboard()
    const separator = getSeparator()
    expect(separator.getAttribute('aria-valuenow')).toBe('468')

    separator.focus()
    fireEvent.keyDown(separator, { key: 'Enter' })

    expect(separator.getAttribute('aria-valuenow')).toBe('468')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('480')

    setViewportWidth(1000)
    expect(separator.getAttribute('aria-valuenow')).toBe('480')
    expect(panelWidthStyle(getPanel())).toBe('480px')
  })

  it('stores the raw default width when double-click resets a viewport-capped width', async () => {
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '700')
    Object.defineProperty(window, 'innerWidth', { configurable: true, writable: true, value: 780 })
    await renderDashboard()
    const separator = getSeparator()
    expect(separator.getAttribute('aria-valuenow')).toBe('468')

    fireEvent.doubleClick(separator)

    expect(separator.getAttribute('aria-valuenow')).toBe('468')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('480')

    setViewportWidth(1000)
    expect(separator.getAttribute('aria-valuenow')).toBe('480')
    expect(panelWidthStyle(getPanel())).toBe('480px')
  })

  it('restores the stored width on mount', async () => {
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '620')
    await renderDashboard()

    expect(getSeparator().getAttribute('aria-valuenow')).toBe('620')
    expect(panelWidthStyle(getPanel())).toBe('620px')
  })

  it('caps a stored preference at the viewport limit without overwriting it', async () => {
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '700')
    Object.defineProperty(window, 'innerWidth', { configurable: true, writable: true, value: 1024 })
    await renderDashboard()

    const separator = getSeparator()
    expect(separator.getAttribute('aria-valuemax')).toBe('614')
    expect(separator.getAttribute('aria-valuenow')).toBe('614')
    expect(panelWidthStyle(getPanel())).toBe('614px')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('700')

    setViewportWidth(1440)
    expect(separator.getAttribute('aria-valuemax')).toBe('720')
    expect(separator.getAttribute('aria-valuenow')).toBe('700')
    expect(panelWidthStyle(getPanel())).toBe('700px')
  })

  it('does not lose a clamped stored preference on a plain click', async () => {
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '700')
    Object.defineProperty(window, 'innerWidth', { configurable: true, writable: true, value: 1024 })
    await renderDashboard()
    const separator = getSeparator()
    expect(separator.getAttribute('aria-valuenow')).toBe('614')

    fireEvent.pointerDown(separator, { button: 0, pointerId: 1, clientX: 500 })
    fireEvent.pointerUp(window, { clientX: 500 })

    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('700')
    expect(separator.getAttribute('aria-valuenow')).toBe('614')

    setViewportWidth(1440)
    expect(separator.getAttribute('aria-valuenow')).toBe('700')
    expect(panelWidthStyle(getPanel())).toBe('700px')
  })

  it('restores the raw stored preference on Escape from a clamped drag start', async () => {
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '700')
    Object.defineProperty(window, 'innerWidth', { configurable: true, writable: true, value: 1024 })
    await renderDashboard()
    const separator = getSeparator()
    expect(separator.getAttribute('aria-valuenow')).toBe('614')

    fireEvent.pointerDown(separator, { button: 0, pointerId: 1, clientX: 500 })
    fireEvent.pointerMove(window, { clientX: 440 })
    await waitFor(() => expect(separator.getAttribute('aria-valuenow')).toBe('554'))

    fireEvent.keyDown(window, { key: 'Escape' })

    expect(separator.getAttribute('aria-valuenow')).toBe('614')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('700')

    setViewportWidth(1440)
    expect(separator.getAttribute('aria-valuenow')).toBe('700')
    expect(panelWidthStyle(getPanel())).toBe('700px')
  })

  it('restores the raw stored preference when a drag returns to its start', async () => {
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '700')
    Object.defineProperty(window, 'innerWidth', { configurable: true, writable: true, value: 1024 })
    await renderDashboard()
    const separator = getSeparator()
    expect(separator.getAttribute('aria-valuenow')).toBe('614')

    fireEvent.pointerDown(separator, { button: 0, pointerId: 1, clientX: 500 })
    fireEvent.pointerMove(window, { clientX: 440 })
    await waitFor(() => expect(separator.getAttribute('aria-valuenow')).toBe('554'))
    fireEvent.pointerMove(window, { clientX: 500 })
    await waitFor(() => expect(separator.getAttribute('aria-valuenow')).toBe('614'))
    fireEvent.pointerUp(window, { clientX: 500 })

    expect(separator.getAttribute('aria-valuenow')).toBe('614')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('700')

    setViewportWidth(1440)
    expect(separator.getAttribute('aria-valuenow')).toBe('700')
    expect(panelWidthStyle(getPanel())).toBe('700px')
  })

  it('keeps a clamped stored preference when a keyboard resize hits the viewport cap', async () => {
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '700')
    Object.defineProperty(window, 'innerWidth', { configurable: true, writable: true, value: 1024 })
    await renderDashboard()
    const separator = getSeparator()
    expect(separator.getAttribute('aria-valuenow')).toBe('614')

    separator.focus()
    fireEvent.keyDown(separator, { key: 'ArrowRight' })

    expect(separator.getAttribute('aria-valuenow')).toBe('614')
    expect(localStorage.getItem(PARAMETERS_PANEL_STORAGE_KEY)).toBe('700')

    setViewportWidth(1440)
    expect(separator.getAttribute('aria-valuenow')).toBe('700')
    expect(panelWidthStyle(getPanel())).toBe('700px')
  })

  it('reclamps the live width when the viewport shrinks', async () => {
    localStorage.setItem(PARAMETERS_PANEL_STORAGE_KEY, '700')
    await renderDashboard()
    const separator = getSeparator()
    expect(separator.getAttribute('aria-valuenow')).toBe('700')

    setViewportWidth(1024)
    expect(separator.getAttribute('aria-valuemax')).toBe('614')
    expect(separator.getAttribute('aria-valuenow')).toBe('614')
    expect(panelWidthStyle(getPanel())).toBe('614px')

    setViewportWidth(800)
    expect(separator.getAttribute('aria-valuemax')).toBe('480')
    expect(separator.getAttribute('aria-valuenow')).toBe('480')
  })

  it('hides the separator while collapsed and restores it when expanded', async () => {
    await renderDashboard()
    const panel = getPanel()

    fireEvent.click(screen.getByTitle('Collapse parameters'))

    expect(panel.classList.contains('collapsed')).toBe(true)
    expect(screen.queryByRole('separator')).toBeNull()
    expect(panelWidthStyle(panel)).toBe('480px')

    fireEvent.click(screen.getByTitle('Expand parameters'))

    expect(panel.classList.contains('collapsed')).toBe(false)
    expect(getSeparator()).toBeTruthy()
  })

  it('keeps the mobile Parameters overlay toggle behavior', async () => {
    await renderDashboard()
    const panel = getPanel()

    fireEvent.click(screen.getByRole('button', { name: /show parameters/i }))
    expect(panel.classList.contains('mobile-open')).toBe(true)
    expect(document.body.classList.contains('mobile-params-open')).toBe(true)
    expect(document.querySelector('.mobile-params-overlay.visible')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: /hide parameters/i }))
    expect(panel.classList.contains('mobile-collapsed')).toBe(true)
    expect(document.body.classList.contains('mobile-params-open')).toBe(false)
    expect(document.querySelector('.mobile-params-overlay.visible')).toBeNull()
  })
})
