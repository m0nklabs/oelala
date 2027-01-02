/** T2I detailed model dropdown: options, per-model defaults and coherent payloads. */
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

const { generateMock } = vi.hoisted(() => ({ generateMock: vi.fn() }))

vi.mock('../../../api', () => ({
  apiFetch: vi.fn().mockResolvedValue({ ok: true, json: async () => ({ loras: [] }) }),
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
vi.mock('../../../components/InfoTooltip', () => ({ default: () => null }))
vi.mock('../../../components/CameraPositionSelector', () => ({
  default: () => null,
  getCameraPositionPrefix: () => '',
}))
vi.mock('../../../components/MediaImportModal', () => ({ default: () => null }))
vi.mock('../../../components/LLMQueueIndicator', () => ({ default: () => null }))
vi.mock('../../../components/ResetDefaultsButton', () => ({ default: () => null }))

import TextToImageTool from '../TextToImageTool'

const MUSE = 'Muse by Stable Yogi Krea2 V4.5 Civ INT8-ConvRot C98.safetensors'
const TURBO = 'krea2_turbo_int8_convrot.safetensors'
const FLUX = 'flux1-dev-fp8'
const FLUX2 = 'flux2-dev-Q4_K_M.gguf'
const SDXL_MODELS = [
  'CyberRealistic_Pony_v14.1_FP16.safetensors',
  'ponyDiffusionV6XL_v6StartWithThisOne.safetensors',
  'reapony_v90.safetensors',
]
const ALL_MODELS = [TURBO, MUSE, FLUX, FLUX2, ...SDXL_MODELS]

const modelSelect = () => screen.getByLabelText('Model')
const selectModel = (value) => fireEvent.change(modelSelect(), { target: { value } })
const fillPrompt = (value) =>
  fireEvent.change(screen.getByPlaceholderText(/A attractive blonde woman/), {
    target: { value },
  })
const clickGenerate = () =>
  fireEvent.click(screen.getByRole('button', { name: /Generate Image/ }))
const toggleAdvanced = () => fireEvent.click(screen.getByText('Advanced Settings'))

describe('TextToImageTool model dropdown', () => {
  beforeEach(() => {
    localStorage.clear()
    generateMock.mockReset()
    generateMock.mockResolvedValue({ prompt_id: 'prompt-1' })
  })

  it('renders a grouped dropdown with every family and model, including Muse', () => {
    render(<TextToImageTool />)
    const select = modelSelect()

    const groupLabels = [...select.querySelectorAll('optgroup')].map((g) => g.label)
    expect(groupLabels).toHaveLength(4)
    expect(groupLabels.some((l) => l.includes('Krea 2'))).toBe(true)
    expect(groupLabels.some((l) => l.includes('Flux'))).toBe(true)
    expect(groupLabels.some((l) => l.includes('Flux 2'))).toBe(true)
    expect(groupLabels.some((l) => l.includes('SDXL-Pony'))).toBe(true)

    expect([...select.options].map((o) => o.value)).toEqual(ALL_MODELS)

    const museOption = [...select.options].find((o) => o.value === MUSE)
    expect(museOption.textContent).toContain('10 steps')
    expect(museOption.textContent).toContain('CFG 1')
    expect(museOption.textContent).toContain('euler/beta')

    const fluxOption = [...select.options].find((o) => o.value === FLUX)
    expect(fluxOption.textContent).toContain('20 steps')
    expect(fluxOption.textContent).toContain('Guidance 3.5')

    const flux2Option = [...select.options].find((o) => o.value === FLUX2)
    expect(flux2Option.textContent).toContain('Guidance 4')
    expect(flux2Option.textContent).toContain('euler/simple')

    const sdxlOption = [...select.options].find((o) => o.value === SDXL_MODELS[0])
    expect(sdxlOption.textContent).toContain('30 steps')
    expect(sdxlOption.textContent).toContain('CFG 7.5')
    expect(sdxlOption.textContent).toContain('dpmpp_2m/karras')
  })

  it('shows a detail panel for the selected model and applies Muse defaults on switch', () => {
    const { container } = render(<TextToImageTool />)

    // Default selection is SDXL: 30 steps / CFG 7.5 / dpmpp_2m / karras
    expect(modelSelect().value).toBe(SDXL_MODELS[0])
    const sdxlPanel = screen.getByTestId('model-detail-panel')
    expect(sdxlPanel.textContent).toContain('SDXL-Pony')
    expect(sdxlPanel.textContent).toContain('FP16')
    expect(sdxlPanel.textContent).toContain('30 steps')
    expect(sdxlPanel.textContent).toContain('CFG 7.5')
    expect(sdxlPanel.textContent).toContain('dpmpp_2m / karras')

    selectModel(MUSE)

    expect(modelSelect().value).toBe(MUSE)
    const musePanel = screen.getByTestId('model-detail-panel')
    expect(musePanel.textContent).toContain('Krea 2')
    expect(musePanel.textContent).toContain('INT8 ConvRot')
    expect(musePanel.textContent).toContain('10 steps')
    expect(musePanel.textContent).toContain('CFG 1')
    expect(musePanel.textContent).toContain('euler / beta')

    // The generation state itself must switch off the SDXL values, not just
    // the detail panel text. Krea 2 advanced sliders: steps 4-20, CFG 0.5-3.
    toggleAdvanced()
    const ranges = [...container.querySelectorAll('input[type="range"]')]
    const stepsRange = ranges.find((input) => input.min === '4')
    const cfgRange = ranges.find((input) => input.min === '0.5')
    expect(stepsRange.value).toBe('10')
    expect(cfgRange.value).toBe('1')
  })

  it('generates Muse with the Krea 2 adapter, Muse checkpoint and 10 steps euler/beta', async () => {
    render(<TextToImageTool />)
    selectModel(MUSE)
    fillPrompt('a cat riding a bicycle')
    clickGenerate()

    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    expect(generateMock).toHaveBeenCalledWith(
      expect.objectContaining({
        operation: 'generate',
        target_type: 'image',
        adapter_hint: 'krea2-local-t2i',
        checkpoint: MUSE,
        prompt: 'a cat riding a bicycle',
        steps: 10,
        cfg: 1,
        sampler: 'euler',
        scheduler: 'beta',
      })
    )
  })

  it('generates Krea 2 Turbo with its 8-step euler/simple defaults', async () => {
    render(<TextToImageTool />)
    selectModel(TURBO)
    fillPrompt('a dog')
    clickGenerate()

    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    expect(generateMock).toHaveBeenCalledWith(
      expect.objectContaining({
        adapter_hint: 'krea2-local-t2i',
        checkpoint: TURBO,
        steps: 8,
        cfg: 1,
        sampler: 'euler',
        scheduler: 'simple',
      })
    )
  })

  it('sends the Flux guidance slider value as cfg for Flux.2', async () => {
    const { container } = render(<TextToImageTool />)
    selectModel(FLUX2)
    fillPrompt('a misty landscape')

    const panel = screen.getByTestId('model-detail-panel')
    expect(panel.textContent).toContain('Flux 2')
    expect(panel.textContent).toContain('GGUF Q4_K_M')
    expect(panel.textContent).toContain('20 steps')
    expect(panel.textContent).toContain('Guidance 4')
    expect(panel.textContent).toContain('euler / simple')

    clickGenerate()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    expect(generateMock).toHaveBeenLastCalledWith(
      expect.objectContaining({
        adapter_hint: 'flux2-local-t2i',
        checkpoint: FLUX2,
        steps: 20,
        cfg: 4,
      })
    )

    // Advanced guidance slider (min 1, max 10) overrides the payload cfg.
    toggleAdvanced()
    const ranges = [...container.querySelectorAll('input[type="range"]')]
    const guidanceRange = ranges.find(
      (input) => input.min === '1' && input.max === '10'
    )
    expect(guidanceRange.value).toBe('4')
    fireEvent.change(guidanceRange, { target: { value: '6' } })
    clickGenerate()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(2))
    expect(generateMock).toHaveBeenLastCalledWith(
      expect.objectContaining({ adapter_hint: 'flux2-local-t2i', cfg: 6 })
    )
  })

  it('resets stale persisted SDXL defaults when hydrating a Krea 2 model', async () => {
    // State saved by the old button grid: selecting Krea 2 Turbo did not
    // reset steps/cfg/sampler/scheduler, so SDXL's 30 steps / CFG 7.5 /
    // dpmpp_2m + karras were persisted with the Krea 2 checkpoint.
    localStorage.setItem(
      'oelala_settings_text_to_image',
      JSON.stringify({
        model: TURBO,
        steps: 30,
        cfg: 7.5,
        guidance: 3.5,
        sampler: 'dpmpp_2m',
        scheduler: 'karras',
        seed: -1,
      })
    )
    render(<TextToImageTool />)
    expect(modelSelect().value).toBe(TURBO)

    fillPrompt('a fox in snow')
    clickGenerate()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    expect(generateMock).toHaveBeenLastCalledWith(
      expect.objectContaining({
        adapter_hint: 'krea2-local-t2i',
        checkpoint: TURBO,
        steps: 8,
        cfg: 1,
        sampler: 'euler',
        scheduler: 'simple',
      })
    )
  })

  it('resets stale persisted sampler/cfg when hydrating Flux.2', async () => {
    localStorage.setItem(
      'oelala_settings_text_to_image',
      JSON.stringify({
        model: FLUX2,
        steps: 30,
        cfg: 7.5,
        guidance: 3.5,
        sampler: 'dpmpp_2m',
        scheduler: 'karras',
        seed: -1,
      })
    )
    render(<TextToImageTool />)
    expect(modelSelect().value).toBe(FLUX2)

    fillPrompt('a misty lake')
    clickGenerate()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    expect(generateMock).toHaveBeenLastCalledWith(
      expect.objectContaining({
        adapter_hint: 'flux2-local-t2i',
        checkpoint: FLUX2,
        steps: 20,
        cfg: 4,
      })
    )
  })

  it('keeps valid persisted Krea 2 sampler pair and custom steps on hydration', async () => {
    localStorage.setItem(
      'oelala_settings_text_to_image',
      JSON.stringify({
        model: MUSE,
        steps: 14,
        cfg: 0.8,
        guidance: 3.5,
        sampler: 'euler',
        scheduler: 'beta',
        seed: -1,
      })
    )
    render(<TextToImageTool />)
    expect(modelSelect().value).toBe(MUSE)

    fillPrompt('a knight')
    clickGenerate()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    expect(generateMock).toHaveBeenLastCalledWith(
      expect.objectContaining({
        adapter_hint: 'krea2-local-t2i',
        checkpoint: MUSE,
        steps: 14,
        cfg: 0.8,
        sampler: 'euler',
        scheduler: 'beta',
      })
    )
  })

  it('keeps imported SDXL sampler/scheduler values on hydration', async () => {
    // Imported workflows can persist SDXL sampler/scheduler values that are
    // not among the UI's buttons; the hydration guard must not reset them.
    localStorage.setItem(
      'oelala_settings_text_to_image',
      JSON.stringify({
        model: SDXL_MODELS[0],
        steps: 25,
        cfg: 6.0,
        guidance: 3.5,
        sampler: 'dpmpp_2m_sde',
        scheduler: 'ddim_uniform',
        seed: -1,
      })
    )
    render(<TextToImageTool />)
    expect(modelSelect().value).toBe(SDXL_MODELS[0])

    fillPrompt('a portrait')
    clickGenerate()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    expect(generateMock).toHaveBeenLastCalledWith(
      expect.objectContaining({
        adapter_hint: 'sdxl-local-t2i',
        checkpoint: SDXL_MODELS[0],
        steps: 25,
        cfg: 6,
        sampler: 'dpmpp_2m_sde',
        scheduler: 'ddim_uniform',
      })
    )
  })
})
