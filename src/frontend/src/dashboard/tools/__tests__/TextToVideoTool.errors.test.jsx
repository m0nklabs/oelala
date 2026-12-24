/** Caller-level regression: a rejected useGeneration() error is shown in the tool. */
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

const { generateMock } = vi.hoisted(() => ({ generateMock: vi.fn() }))

vi.mock('../../../api', () => ({
  apiFetch: vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) }),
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
  default: () => ({ generate: generateMock, loading: false, error: null }),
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

import TextToVideoTool from '../TextToVideoTool'

describe('TextToVideoTool error surfacing', () => {
  beforeEach(() => {
    generateMock.mockReset()
  })

  it('renders the rejected generation error message', async () => {
    generateMock.mockRejectedValue(
      new Error("Requested adapter 'ltx23-cloud-i2v' not found")
    )
    render(<TextToVideoTool />)

    fireEvent.click(screen.getByRole('button', { name: /Generate Video/i }))

    expect(
      await screen.findByText("Requested adapter 'ltx23-cloud-i2v' not found")
    ).toBeTruthy()
    expect(generateMock).toHaveBeenCalledTimes(1)
  })

  it('clears the error banner on a successful retry', async () => {
    generateMock
      .mockRejectedValueOnce(new Error('Temporary failure'))
      .mockResolvedValueOnce({ prompt_id: 'prompt-1' })
    render(<TextToVideoTool />)

    fireEvent.click(screen.getByRole('button', { name: /Generate Video/i }))
    expect(await screen.findByText('Temporary failure')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: /Generate Video/i }))
    await waitFor(() => {
      expect(screen.queryByText('Temporary failure')).toBeNull()
    })
    expect(generateMock).toHaveBeenCalledTimes(2)
  })
})
