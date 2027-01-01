/** Dashboard output panel hand-offs for the I2V creations picker (issue #487). */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'

const h = vi.hoisted(() => ({
  toolProps: { current: null },
  mediaProps: { current: null },
  selectCreation: vi.fn(),
}))

vi.mock('../Sidebar', () => ({ default: () => null }))
vi.mock('../OutputPanel', () => ({
  default: () => <div data-testid="output-panel" />,
}))
vi.mock('../QueueIndicator', () => ({ default: () => null }))
vi.mock('../../components/UserMenu', () => ({ default: () => null }))
vi.mock('../../components/Footer', () => ({ default: () => null }))
vi.mock('../../components/LegalModal', () => ({ default: () => null }))
vi.mock('../../components/LoginModal', () => ({ default: () => null }))
vi.mock('../../components/LogViewer', () => ({ default: () => null }))
vi.mock('../tools/ImageToVideoTool', () => ({
  default: (props) => {
    h.toolProps.current = props
    return (
      <div data-testid="image-to-video-tool">
        <button
          onClick={() => props.onCreationsModeChange?.(true, h.selectCreation)}
        >
          enter-creations
        </button>
        <button onClick={() => props.onCreationsModeChange?.(false, null)}>
          leave-creations
        </button>
        <button
          onClick={() =>
            props.onOutput?.({
              kind: 'video',
              url: '/media/generated/out.mp4',
              filename: 'out.mp4',
            })
          }
        >
          show-output
        </button>
      </div>
    )
  },
}))
vi.mock('../tools/MyMediaTool', () => ({
  default: (props) => {
    h.mediaProps.current = props
    return (
      <div
        data-testid="media-stub"
        data-selection-mode={String(props.selectionMode)}
        data-filter={props.filter}
      >
        <button
          onClick={() =>
            props.onSelectItem?.({
              filename: 'picked.png',
              url: '/user/media/images/picked.png',
              type: 'image',
            })
          }
        >
          pick-item
        </button>
      </div>
    )
  },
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

const fetchMock = vi.fn()

const renderDashboard = async () => {
  const view = render(<Dashboard />)
  await screen.findByTestId('image-to-video-tool')
  await screen.findByTestId('media-stub')
  return view
}

beforeEach(() => {
  localStorage.clear()
  document.body.className = ''
  h.toolProps.current = null
  h.mediaProps.current = null
  h.selectCreation.mockReset()
  fetchMock.mockReset()
  fetchMock.mockResolvedValue({
    ok: true,
    json: async () => ({ status: 'healthy', version: '1.0.9', comfyui_available: false }),
  })
  vi.stubGlobal('fetch', fetchMock)
})

describe('Dashboard I2V creations picker hand-off', () => {
  it('shows the image picker over an active output and selects through it', async () => {
    await renderDashboard()

    fireEvent.click(screen.getByRole('button', { name: 'show-output' }))
    expect(screen.getByTestId('output-panel')).toBeInTheDocument()
    expect(screen.queryByTestId('media-stub')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'enter-creations' }))
    await screen.findByTestId('media-stub')
    expect(screen.queryByTestId('output-panel')).toBeNull()
    expect(h.mediaProps.current.selectionMode).toBe(true)
    expect(h.mediaProps.current.filter).toBe('image')
    expect(h.mediaProps.current.onSelectItem).toBe(h.selectCreation)

    fireEvent.click(screen.getByRole('button', { name: 'pick-item' }))
    expect(h.selectCreation).toHaveBeenCalledWith({
      filename: 'picked.png',
      url: '/user/media/images/picked.png',
      type: 'image',
    })

    fireEvent.click(screen.getByRole('button', { name: 'leave-creations' }))
    await waitFor(() => expect(screen.getByTestId('output-panel')).toBeInTheDocument())
    expect(screen.queryByTestId('media-stub')).toBeNull()
  })

  it('keeps the onCreationsModeChange callback stable across Dashboard renders', async () => {
    await renderDashboard()
    const first = h.toolProps.current.onCreationsModeChange
    expect(typeof first).toBe('function')

    fireEvent.click(screen.getByRole('button', { name: 'enter-creations' }))
    expect(h.toolProps.current.onCreationsModeChange).toBe(first)

    fireEvent.click(screen.getByRole('button', { name: 'show-output' }))
    expect(h.toolProps.current.onCreationsModeChange).toBe(first)

    fireEvent.click(screen.getByRole('button', { name: 'leave-creations' }))
    expect(h.toolProps.current.onCreationsModeChange).toBe(first)
  })
})
