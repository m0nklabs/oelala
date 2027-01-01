/** I2V "From My Creations" hand-off: tab toggles picker mode, selecting loads a File. */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'

const mocks = vi.hoisted(() => ({
  generateMock: vi.fn(),
  apiFetchMock: vi.fn(),
}))

vi.mock('../../../api', () => ({
  apiFetch: mocks.apiFetchMock,
  uploadUserMedia: vi.fn().mockResolvedValue({}),
}))
vi.mock('../../../contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'user-1' }, requestLogin: vi.fn() }),
}))
vi.mock('../../../contexts/NSFWContext', () => ({
  useNSFW: () => ({ nsfwEnabled: false }),
}))
vi.mock('../../../hooks/useLLMEnhance', () => ({
  default: () => ({
    enhance: vi.fn(),
    isLoading: false,
    queuePosition: null,
    error: null,
    cancel: vi.fn(),
  }),
}))
vi.mock('../../../hooks/useGeneration', () => ({
  default: () => ({ generate: mocks.generateMock, loading: false, error: null }),
}))
vi.mock('../../../hooks/useToolProfile', () => ({
  useToolProfile: () => ({
    settings: {},
    updateSettings: vi.fn(),
    saveAs: vi.fn(),
    profiles: [],
    presets: [],
    loadProfiles: vi.fn(),
    switchProfile: vi.fn(),
    deleteProfile: vi.fn(),
    applyPreset: vi.fn(),
    loaded: true,
    saving: false,
    activeProfile: null,
  }),
}))
vi.mock('../../../components/InfoTooltip', () => ({ default: () => null }))
vi.mock('../../../components/CameraMotionSelector', () => ({
  default: () => null,
  getCameraMotionPrefix: () => '',
}))
vi.mock('../../../components/MediaImportModal', () => ({ default: () => null }))
vi.mock('../../../components/LLMQueueIndicator', () => ({ default: () => null }))
vi.mock('../../../components/AISuggestPanel', () => ({ default: () => null }))

import ImageToVideoTool from '../ImageToVideoTool'

describe('ImageToVideoTool creations picker hand-off', () => {
  beforeEach(() => {
    mocks.generateMock.mockReset()
    mocks.apiFetchMock.mockReset()
  })

  it('enters picker mode on the creations tab and loads the selected creation', async () => {
    mocks.apiFetchMock.mockImplementation(async (url) => {
      if (String(url).includes('/user/media/images/pick.png')) {
        return {
          ok: true,
          blob: async () => new Blob(['image-bytes'], { type: 'image/png' }),
        }
      }
      return { ok: false, status: 404, json: async () => ({}) }
    })
    const onOutput = vi.fn()
    const onCreationsModeChange = vi.fn()
    render(
      <ImageToVideoTool
        onOutput={onOutput}
        onCreationsModeChange={onCreationsModeChange}
      />
    )

    fireEvent.click(screen.getByRole('button', { name: /From My Creations/i }))
    await waitFor(() =>
      expect(onCreationsModeChange).toHaveBeenCalledWith(true, expect.any(Function))
    )
    const selectCreation = onCreationsModeChange.mock.calls.find(
      ([enabled]) => enabled === true
    )[1]

    await act(async () => {
      await selectCreation({
        filename: 'pick.png',
        url: '/user/media/images/pick.png',
        type: 'image',
      })
    })

    await waitFor(() => expect(onOutput).toHaveBeenCalledTimes(1))
    expect(onOutput).toHaveBeenCalledWith(
      expect.objectContaining({
        kind: 'image',
        filename: 'pick.png',
        meta: expect.objectContaining({ source: 'my-creations' }),
      })
    )
    expect(onOutput.mock.calls[0][0].url).toContain('/user/media/images/pick.png')
    expect(await screen.findByAltText('Preview')).toBeInTheDocument()
    await waitFor(() =>
      expect(onCreationsModeChange).toHaveBeenLastCalledWith(false, selectCreation)
    )
  })

  it('reports a failed fetch without emitting an output', async () => {
    mocks.apiFetchMock.mockResolvedValue({
      ok: false,
      status: 403,
      json: async () => ({}),
    })
    const onOutput = vi.fn()
    const onCreationsModeChange = vi.fn()
    render(
      <ImageToVideoTool
        onOutput={onOutput}
        onCreationsModeChange={onCreationsModeChange}
      />
    )

    fireEvent.click(screen.getByRole('button', { name: /From My Creations/i }))
    await waitFor(() =>
      expect(onCreationsModeChange).toHaveBeenCalledWith(true, expect.any(Function))
    )
    const selectCreation = onCreationsModeChange.mock.calls.find(
      ([enabled]) => enabled === true
    )[1]

    await act(async () => {
      await selectCreation({
        filename: 'missing.png',
        url: '/user/media/images/missing.png',
        type: 'image',
      })
    })

    expect(onOutput).not.toHaveBeenCalled()
    expect(screen.getByText('Failed to load selected image')).toBeTruthy()
  })
})
