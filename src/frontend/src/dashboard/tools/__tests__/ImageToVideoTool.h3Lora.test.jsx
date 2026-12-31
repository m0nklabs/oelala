/** MiniMax-H3 I2V settings: steps, seed, single-stage LoRA stack and payload (#430). */
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react'

const { generateMock, apiFetchMock, profileState } = vi.hoisted(() => ({
  generateMock: vi.fn(),
  apiFetchMock: vi.fn(),
  profileState: { settings: {} },
}))

vi.mock('../../../api', () => ({
  apiFetch: (...args) => apiFetchMock(...args),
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
vi.mock('../../../hooks/useToolProfile', async () => {
  const React = await import('react')
  return {
    useToolProfile: (_toolName, defaultSettings, options) => {
      const loadedRef = React.useRef(false)
      React.useEffect(() => {
        if (loadedRef.current) return
        loadedRef.current = true
        options?.onLoad?.({ ...defaultSettings, ...profileState.settings })
        // eslint-disable-next-line react-hooks/exhaustive-deps
      }, [])
      return {
        settings: profileState.settings,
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
      }
    },
  }
})
vi.mock('../../../components/InfoTooltip', () => ({ default: () => null }))
vi.mock('../../../components/CameraMotionSelector', () => ({
  default: () => null,
  getCameraMotionPrefix: () => '',
}))
vi.mock('../../../components/MediaImportModal', () => ({ default: () => null }))
vi.mock('../../../components/LLMQueueIndicator', () => ({ default: () => null }))
vi.mock('../../../components/AISuggestPanel', () => ({ default: () => null }))

import ImageToVideoTool from '../ImageToVideoTool'

const H3_LORA_PATH = 'minimax-h3/MMH3_AllInOne-000004.comfy.safetensors'

const LORAS_RESPONSE = {
  loras: [
    {
      path: H3_LORA_PATH,
      name: 'MMH3_AllInOne-000004.comfy',
      category: 'minimax-h3',
      base_model: 'minimax_h3',
      size_mb: 1234.5,
      nsfw: false,
    },
    {
      path: 'minimax-h3/MMH3_Detailer.safetensors',
      name: 'MMH3_Detailer',
      category: 'minimax-h3',
      base_model: 'minimax_h3',
      size_mb: 64,
      nsfw: false,
    },
    {
      path: 'ltx/ltx23_style.safetensors',
      name: 'ltx23_style',
      category: 'ltx',
      base_model: 'ltx2',
      size_mb: 100,
      nsfw: false,
    },
    {
      path: 'wan22/wan22_style.safetensors',
      name: 'wan22_style',
      category: 'wan22',
      base_model: 'wan22',
      size_mb: 100,
      nsfw: false,
    },
  ],
  high_noise: [],
  low_noise: [],
  general: [],
  by_category: {
    'minimax-h3': [
      {
        path: H3_LORA_PATH,
        name: 'MMH3_AllInOne-000004.comfy',
        category: 'minimax-h3',
        base_model: 'minimax_h3',
        size_mb: 1234.5,
        nsfw: false,
      },
      {
        path: 'minimax-h3/MMH3_Detailer.safetensors',
        name: 'MMH3_Detailer',
        category: 'minimax-h3',
        base_model: 'minimax_h3',
        size_mb: 64,
        nsfw: false,
      },
    ],
    ltx: [
      {
        path: 'ltx/ltx23_style.safetensors',
        name: 'ltx23_style',
        category: 'ltx',
        base_model: 'ltx2',
        size_mb: 100,
        nsfw: false,
      },
    ],
    wan22: [
      {
        path: 'wan22/wan22_style.safetensors',
        name: 'wan22_style',
        category: 'wan22',
        base_model: 'wan22',
        size_mb: 100,
        nsfw: false,
      },
    ],
  },
  count: 4,
}

const fileInput = (container) => container.querySelector('input[type="file"]')

const uploadImage = (container) => {
  const file = new File(['image'], 'source.png', { type: 'image/png' })
  fireEvent.change(fileInput(container), { target: { files: [file] } })
}

const submit = () => {
  fireEvent.click(screen.getByRole('button', { name: /Generate from Image/i }))
}

const modelSelect = (container) =>
  [...container.querySelectorAll('select')].find((select) =>
    [...select.options].some((option) => option.value === 'minimax_h3')
  )

const openH3Settings = () => {
  fireEvent.click(screen.getByText('🎥 MiniMax H3 Settings'))
  return screen.getByLabelText('Sampling steps')
}

const openH3LoraStack = () => {
  fireEvent.click(screen.getByText('🎨 LoRA Stack'))
  fireEvent.click(screen.getByRole('button', { name: '+ Add LoRA' }))
  return screen.getByLabelText('H3 LoRA 1')
}

describe('ImageToVideoTool H3 settings and LoRA stack', () => {
  beforeEach(() => {
    generateMock.mockReset()
    generateMock.mockResolvedValue({ prompt_id: 'prompt-1' })
    profileState.settings = {}
    apiFetchMock.mockReset()
    apiFetchMock.mockImplementation(async (url) => {
      if (url === '/loras') return { ok: true, json: async () => LORAS_RESPONSE }
      return { ok: true, json: async () => ({}) }
    })
  })

  it('renders H3 steps, seed and only minimax-h3 LoRAs in the stack', async () => {
    const { container } = render(<ImageToVideoTool />)

    expect(screen.getByText('🎥 MiniMax H3 Settings')).toBeTruthy()
    const steps = openH3Settings()
    expect(steps).toHaveAttribute('min', '8')
    expect(steps).toHaveAttribute('max', '50')
    expect(steps).toHaveValue('20')

    const seed = screen.getByLabelText('Seed')
    expect(seed).toHaveValue(-1)
    fireEvent.change(seed, { target: { value: '42' } })
    expect(seed).toHaveValue(42)
    fireEvent.click(screen.getByRole('button', { name: 'Random' }))
    expect(seed).toHaveValue(-1)

    const loraSelect = openH3LoraStack()
    const option = await within(loraSelect).findByRole('option', {
      name: /MMH3_AllInOne-000004\.comfy \(1234\.5MB\)/,
    })
    expect(option.value).toBe(H3_LORA_PATH)
    expect(
      within(loraSelect).getByRole('option', { name: /MMH3_Detailer \(64MB\)/ })
    ).toBeTruthy()
    expect(within(loraSelect).queryByRole('option', { name: /ltx23_style/ })).toBeNull()
    expect(within(loraSelect).queryByRole('option', { name: /wan22_style/ })).toBeNull()
    expect(
      screen.getByText(/Single-stage model — one LoRA selector per slot\. Max 5/)
    ).toBeTruthy()
    expect(modelSelect(container)).toBeTruthy()
  })

  it('includes the selected H3 LoRA and sampling steps in the submit payload', async () => {
    const { container } = render(<ImageToVideoTool />)
    uploadImage(container)

    const steps = openH3Settings()
    fireEvent.change(steps, { target: { value: '30' } })
    expect(steps).toHaveValue('30')

    const seed = screen.getByLabelText('Seed')
    fireEvent.change(seed, { target: { value: '42' } })
    expect(seed).toHaveValue(42)

    const loraSelect = openH3LoraStack()
    await within(loraSelect).findByRole('option', { name: /MMH3_AllInOne-000004\.comfy/ })
    fireEvent.change(loraSelect, { target: { value: H3_LORA_PATH } })
    expect(loraSelect).toHaveValue(H3_LORA_PATH)

    // Strength 0 must stay 0 rather than snap back to the 1.0 fallback.
    const strength = screen.getByLabelText('H3 LoRA 1 strength')
    fireEvent.change(strength, { target: { value: '0' } })
    expect(strength).toHaveValue('0')
    expect(screen.getByText('0.00')).toBeTruthy()

    submit()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    const payload = generateMock.mock.calls[0][0]
    expect(payload.steps).toBe(30)
    expect(payload.seed).toBe(42)
    expect(payload.loras).toEqual([{ name: H3_LORA_PATH, strength: 0 }])
  })

  it('clamps an out-of-range H3 steps value to the adapter range', async () => {
    profileState.settings = { steps: 6, modelMode: 'minimax_h3' }
    const { container, unmount } = render(<ImageToVideoTool />)
    const steps = openH3Settings()
    await waitFor(() => expect(steps).toHaveValue('8'))
    uploadImage(container)
    submit()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    expect(generateMock.mock.calls[0][0].steps).toBe(8)
    unmount()

    // LTX keeps its own 1-30 steps range: a restored steps value is not clamped.
    profileState.settings = { steps: 6, modelMode: 'ltx2' }
    const { container: ltxContainer } = render(<ImageToVideoTool />)
    fireEvent.click(screen.getByText('⚡ LTX-2.3 Settings'))
    expect(
      [...ltxContainer.querySelectorAll('input[type="number"]')].some(
        (input) => input.value === '6'
      )
    ).toBe(true)
  })

  it('allows clearing and editing the H3 seed without snapping back', async () => {
    render(<ImageToVideoTool />)
    openH3Settings()
    const seed = screen.getByLabelText('Seed')
    fireEvent.change(seed, { target: { value: '42' } })
    expect(seed).toHaveValue(42)
    fireEvent.change(seed, { target: { value: '' } })
    expect(seed.value).toBe('')
    fireEvent.change(seed, { target: { value: '7' } })
    expect(seed).toHaveValue(7)
    fireEvent.change(seed, { target: { value: '' } })
    fireEvent.blur(seed)
    expect(seed).toHaveValue(7)
    fireEvent.change(seed, { target: { value: '' } })
    expect(seed.value).toBe('')
    fireEvent.click(screen.getByRole('button', { name: 'Random' }))
    expect(seed).toHaveValue(-1)
  })

  it('drops empty H3 LoRA slots and restored cross-mode entries before submit', async () => {
    profileState.settings = {
      modelMode: 'minimax_h3',
      loraConfigs: [
        { name: 'ltx/ltx23_style.safetensors', strength: 1.0 },
        { name: H3_LORA_PATH, strength: 1.0 },
      ],
    }
    const { container } = render(<ImageToVideoTool />)
    uploadImage(container)
    openH3Settings()
    fireEvent.click(screen.getByText('🎨 LoRA Stack'))

    // The stale LTX entry from the restored profile is dropped; the H3 entry stays.
    expect(screen.getAllByLabelText(/^H3 LoRA \d+$/)).toHaveLength(1)
    const loraSelect = screen.getByLabelText('H3 LoRA 1')
    await within(loraSelect).findByRole('option', { name: /MMH3_AllInOne-000004\.comfy/ })
    expect(loraSelect).toHaveValue(H3_LORA_PATH)

    // An untouched added slot is not submitted.
    fireEvent.click(screen.getByRole('button', { name: '+ Add LoRA' }))
    expect(screen.getAllByLabelText(/^H3 LoRA \d+$/)).toHaveLength(2)
    // The active badge counts only named LoRAs, not the untouched slot.
    expect(screen.getByText('1 active')).toBeTruthy()
    expect(screen.queryByText('2 active')).toBeNull()
    submit()
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    expect(generateMock.mock.calls[0][0].loras).toEqual([
      { name: H3_LORA_PATH, strength: 1 },
    ])
  })

  it('does not render the H3 settings block in LTX mode', async () => {
    const { container } = render(<ImageToVideoTool />)
    expect(screen.getByText('🎥 MiniMax H3 Settings')).toBeTruthy()
    openH3Settings()
    const loraSelect = openH3LoraStack()
    await within(loraSelect).findByRole('option', { name: /MMH3_AllInOne-000004\.comfy/ })

    fireEvent.change(modelSelect(container), { target: { value: 'ltx2' } })

    expect(screen.queryByText('🎥 MiniMax H3 Settings')).toBeNull()
    expect(screen.queryByLabelText('Sampling steps')).toBeNull()
    expect(screen.getByText('⚡ LTX-2.3 Settings')).toBeTruthy()
  })

  it('renders the H3 settings block and local note for minimax_h3_local', async () => {
    const { container } = render(<ImageToVideoTool />)
    fireEvent.change(modelSelect(container), { target: { value: 'minimax_h3_local' } })

    expect(screen.getByText('🎥 MiniMax H3 Settings')).toBeTruthy()
    openH3Settings()
    expect(
      screen.getByText(/MiniMax H3 draait lokaal op je Windows-PC ComfyUI/)
    ).toBeTruthy()
  })

  it('caps the H3 LoRA stack at five entries and allows removal', async () => {
    render(<ImageToVideoTool />)
    openH3Settings()
    fireEvent.click(screen.getByText('🎨 LoRA Stack'))

    for (let index = 0; index < 5; index += 1) {
      fireEvent.click(screen.getByRole('button', { name: '+ Add LoRA' }))
    }
    expect(screen.getAllByLabelText(/^H3 LoRA \d+$/)).toHaveLength(5)
    expect(screen.getByRole('button', { name: '+ Add LoRA' })).toBeDisabled()

    fireEvent.click(screen.getAllByRole('button', { name: '✕ Remove' })[0])
    await waitFor(() =>
      expect(screen.getAllByLabelText(/^H3 LoRA \d+$/)).toHaveLength(4)
    )
    expect(screen.getByRole('button', { name: '+ Add LoRA' })).toBeEnabled()
  })
})
