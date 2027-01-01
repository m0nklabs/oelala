/** Regression: H3 I2V payloads use 24fps grid frames, not the hidden stale `fps` state. */
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

const { generateMock } = vi.hoisted(() => ({ generateMock: vi.fn() }))

vi.mock('../../../api', () => ({
  apiFetch: vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) }),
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

import ImageToVideoTool from '../ImageToVideoTool'

const durationRange = (container) =>
  [...container.querySelectorAll('input[type="range"]')].find(
    (input) => input.min === '5' || input.min === '3'
  )

const fileInput = (container) => container.querySelector('input[type="file"]')

const modelSelect = (container) =>
  [...container.querySelectorAll('select')].find((select) =>
    [...select.options].some((option) => option.value === 'minimax_h3')
  )

const h3VariantSelect = (container) =>
  [...container.querySelectorAll('select')].find((select) =>
    [...select.options].some((option) => option.value === 'eros_int8_turbo')
  )

const uploadImage = (container) => {
  const file = new File(['image'], 'source.png', { type: 'image/png' })
  fireEvent.change(fileInput(container), { target: { files: [file] } })
}

const submit = () => {
  fireEvent.click(screen.getByRole('button', { name: /Generate from Image/i }))
}

describe('ImageToVideoTool H3 duration frames', () => {
  beforeEach(() => {
    generateMock.mockReset()
    generateMock.mockResolvedValue({ prompt_id: 'prompt-1' })
  })

  it('sends 362 frames at 24 fps for a 15s H3 selection', async () => {
    const { container } = render(<ImageToVideoTool />)
    uploadImage(container)

    const range = durationRange(container)
    expect(range.min).toBe('5')
    fireEvent.change(range, { target: { value: '15' } })
    expect(screen.getByText(/15s \(362f\)/)).toBeTruthy()

    submit()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    const payload = generateMock.mock.calls[0][0]
    expect(payload.frames).toBe(362)
    expect(payload.fps).toBe(24)
  })

  it('sends 243 frames at 24 fps for a 10s H3 selection', async () => {
    const { container } = render(<ImageToVideoTool />)
    uploadImage(container)

    fireEvent.change(durationRange(container), { target: { value: '10' } })
    expect(screen.getByText(/10s \(243f\)/)).toBeTruthy()

    submit()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    const payload = generateMock.mock.calls[0][0]
    expect(payload.frames).toBe(243)
    expect(payload.fps).toBe(24)
  })

  it('clamps an H3 selection below 5s to 124 frames at 24 fps', async () => {
    const { container } = render(<ImageToVideoTool />)
    uploadImage(container)

    const range = durationRange(container)
    expect(range.min).toBe('5')
    fireEvent.change(range, { target: { value: '3' } })
    expect(screen.getByText(/5s \(124f\)/)).toBeTruthy()

    submit()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    const payload = generateMock.mock.calls[0][0]
    expect(payload.frames).toBe(124)
    expect(payload.fps).toBe(24)
  })

  it('keeps fps-based frames for a non-H3 mode', async () => {
    const { container } = render(<ImageToVideoTool />)
    uploadImage(container)

    fireEvent.change(modelSelect(container), { target: { value: 'ltx2' } })
    // LTX-2.3 resets duration to 5s and leaves the saved fps (16) in effect.
    expect(durationRange(container).min).toBe('3')
    expect(screen.getByText(/5s \(80f\)/)).toBeTruthy()

    submit()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    const payload = generateMock.mock.calls[0][0]
    expect(payload.frames).toBe(80)
    expect(payload.fps).toBe(16)
  })

  it('selects the H3 model variant from a dropdown', async () => {
    const { container } = render(<ImageToVideoTool />)
    uploadImage(container)

    const select = h3VariantSelect(container)
    expect(select).toBeTruthy()
    expect(select.tagName).toBe('SELECT')
    const values = [...select.options].map((option) => option.value)
    expect(values).toEqual(
      expect.arrayContaining([
        'eros',
        'eros_int8_turbo',
        'eros_int8',
        'dasiwa_turbo',
        'dasiwa',
        'sulphur',
        'sulphur_w4a8',
        'official',
      ])
    )
    expect(select.options[0].textContent).toMatch(/Eros v1\.0/)

    fireEvent.change(select, { target: { value: 'eros_int8' } })
    submit()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    expect(generateMock.mock.calls[0][0].model_variant).toBe('eros_int8')
  })

  it('sends the Sulphur-3 W4A8 variant selection', async () => {
    const { container } = render(<ImageToVideoTool />)
    uploadImage(container)

    const select = h3VariantSelect(container)
    fireEvent.change(select, { target: { value: 'sulphur_w4a8' } })
    submit()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    expect(generateMock.mock.calls[0][0].model_variant).toBe('sulphur_w4a8')
  })
})
