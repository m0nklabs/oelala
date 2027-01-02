/** I2I active model card: engine-aware checkpoints and Qwen-Image-Edit 2511 (#518). */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const { generateMock, apiFetchMock } = vi.hoisted(() => ({
  generateMock: vi.fn(),
  apiFetchMock: vi.fn(),
}))

vi.mock('../../../contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'user-1' }, requestLogin: vi.fn() }),
}))
vi.mock('../../../hooks/useGeneration', () => ({
  default: () => ({ generate: generateMock, loading: false, error: null }),
}))
vi.mock('../../../components/InfoTooltip', () => ({ default: () => null }))
vi.mock('../../../config', () => ({ DEBUG: false, getMediaUrl: (url) => url }))
vi.mock('../../../api', () => ({
  apiFetch: (...args) => apiFetchMock(...args),
}))
vi.mock('../../../utils/mediaUtils', () => ({ extractVideoFirstFrame: vi.fn() }))
vi.mock('../../../components/MediaImportModal', () => ({ default: () => null }))
vi.mock('../../../components/CreationsPickerModal', () => ({ default: () => null }))

import ImageToImageTool from '../ImageToImageTool'

const LOCAL_CYBER = 'CyberRealistic_Pony_v14.1_FP16.safetensors'
const LOCAL_PONY = 'ponyDiffusionV6XL_v6StartWithThisOne.safetensors'
const LOCAL_REAPONY = 'reapony_v90.safetensors'
const CLOUD_JUGGERNAUT = 'juggernautXL_ragnarok.safetensors'

const uploadImage = (container) => {
  const input = container.querySelector('input[type="file"]')
  fireEvent.change(input, {
    target: { files: [new File(['image'], 'source.png', { type: 'image/png' })] },
  })
}

const modelSelect = () => screen.getByLabelText('Transformation model')

const optionValues = (select) => [...select.options].map((option) => option.value)

describe('ImageToImageTool model visibility', () => {
  beforeEach(() => {
    localStorage.clear()
    generateMock.mockReset()
    generateMock.mockResolvedValue({ prompt_id: 'prompt-518' })
    apiFetchMock.mockReset()
    apiFetchMock.mockImplementation(async () => ({
      ok: true,
      json: async () => ({ count: 0, by_category: {} }),
    }))
  })

  it('shows a visible Model card with the three local checkpoints by default', () => {
    render(<ImageToImageTool />)

    const card = screen.getByTestId('i2i-model-card')
    expect(card).toBeTruthy()
    expect(within(card).getByTestId('i2i-active-model-badge')).toHaveTextContent('CyberRealistic Pony')

    const select = modelSelect()
    expect(select.value).toBe(LOCAL_CYBER)
    expect(optionValues(select)).toEqual([LOCAL_CYBER, LOCAL_PONY, LOCAL_REAPONY])

    const detail = screen.getByTestId('i2i-model-detail')
    expect(detail).toHaveTextContent(/Active model:\s*CyberRealistic Pony/)
    expect(detail).toHaveTextContent(/Family:\s*SDXL/)
    expect(detail).toHaveTextContent(/Format:\s*FP16 SafeTensors/)
    expect(detail).toHaveTextContent(/Engine:\s*Local ComfyUI/)
    expect(detail).toHaveTextContent(LOCAL_CYBER)

    // One source of truth: the old Transformation-card Model select is gone.
    expect(screen.getAllByRole('combobox')).toHaveLength(1)
  })

  it('offers cloud worker checkpoints and falls back when the current model is unavailable', () => {
    render(<ImageToImageTool />)

    fireEvent.click(screen.getByRole('button', { name: /Cloud Engine/ }))
    let select = modelSelect()
    expect(optionValues(select)).toEqual([LOCAL_PONY, CLOUD_JUGGERNAUT])
    // CyberRealistic Pony is local-only, so cloud falls back to Pony V6.
    expect(select.value).toBe(LOCAL_PONY)
    expect(screen.getByTestId('i2i-model-detail')).toHaveTextContent(/Engine:\s*RunPod I2I worker \(cloud\)/)
    expect(screen.getByTestId('i2i-model-detail')).toHaveTextContent(/fetched on demand/i)
    expect(screen.getByTestId('i2i-model-detail')).toHaveTextContent(/worker image is rebuilt/i)

    fireEvent.change(select, { target: { value: CLOUD_JUGGERNAUT } })
    expect(select.value).toBe(CLOUD_JUGGERNAUT)
    expect(screen.getByTestId('i2i-model-detail')).toHaveTextContent(/Active model:\s*Juggernaut XL Ragnarok/)

    // Juggernaut XL is cloud-only, so local falls back to CyberRealistic Pony.
    fireEvent.click(screen.getByRole('button', { name: /Local Engine/ }))
    select = modelSelect()
    expect(select.value).toBe(LOCAL_CYBER)
    expect(optionValues(select)).toHaveLength(3)

    // Pony V6 exists on both engines and survives the switch.
    fireEvent.change(select, { target: { value: LOCAL_PONY } })
    fireEvent.click(screen.getByRole('button', { name: /Cloud Engine/ }))
    expect(modelSelect().value).toBe(LOCAL_PONY)
  })

  it('normalizes a stale saved checkpoint to the selected engine default on load', () => {
    localStorage.setItem(
      'oelala_settings_image_to_image',
      JSON.stringify({ mode: 'transform', engine: 'cloud', checkpoint: LOCAL_REAPONY })
    )
    render(<ImageToImageTool />)
    expect(modelSelect().value).toBe(LOCAL_PONY)
  })

  it('shows Qwen-Image-Edit 2511 in AI Edit and removes stale JIB Mix copy', () => {
    const { container } = render(<ImageToImageTool />)
    fireEvent.click(screen.getByRole('button', { name: /AI Edit/ }))

    expect(screen.getByTestId('i2i-model-card')).toBeTruthy()
    const select = screen.getByLabelText('Edit model')
    expect(select.value).toBe('default')
    expect(optionValues(select)).toEqual(['default'])
    expect(screen.getByRole('option', { name: 'Qwen-Image-Edit 2511' }).value).toBe('default')

    const detail = screen.getByTestId('i2i-model-detail')
    expect(detail).toHaveTextContent(/Active model:\s*Qwen-Image-Edit 2511/)
    expect(detail).toHaveTextContent('qwen_image_edit_2511_fp8mixed.safetensors')
    expect(detail).toHaveTextContent(/Format:\s*fp8mixed UNET/)
    expect(detail).toHaveTextContent(/Engine:\s*RunPod I2I worker \(cloud\)/)
    expect(detail).toHaveTextContent(/40 steps \/ CFG 4/)
    expect(detail).toHaveTextContent(/4 steps \/ CFG 1/)

    expect(container.textContent).not.toMatch(/JIB Mix/i)
    expect(screen.queryByText('I2I Edit Model')).toBeNull()
    expect(screen.getAllByRole('combobox')).toHaveLength(1)
  })

  it('sends the selected transform checkpoint in the request payload', async () => {
    const { container } = render(<ImageToImageTool />)
    uploadImage(container)

    const select = modelSelect()
    fireEvent.change(select, { target: { value: LOCAL_REAPONY } })
    expect(select.value).toBe(LOCAL_REAPONY)

    fireEvent.click(screen.getByRole('button', { name: /Transform Image/ }))
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    const payload = generateMock.mock.calls[0][0]
    expect(payload.checkpoint).toBe(LOCAL_REAPONY)
    expect(payload.adapter_hint).toBe('local-i2i-transform')
  })

  it('sends the selected cloud checkpoint with the cloud transform hint', async () => {
    const { container } = render(<ImageToImageTool />)
    fireEvent.click(screen.getByRole('button', { name: /Cloud Engine/ }))
    uploadImage(container)
    fireEvent.change(modelSelect(), { target: { value: CLOUD_JUGGERNAUT } })

    fireEvent.click(screen.getByRole('button', { name: /Transform Image/ }))
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    const payload = generateMock.mock.calls[0][0]
    expect(payload.checkpoint).toBe(CLOUD_JUGGERNAUT)
    expect(payload.adapter_hint).toBe('cloud-i2i-transform')
  })

  it('sends edit_model default with the cloud edit hint for AI Edit', async () => {
    const { container } = render(<ImageToImageTool />)
    fireEvent.click(screen.getByRole('button', { name: /AI Edit/ }))
    uploadImage(container)
    fireEvent.change(screen.getByPlaceholderText(/Describe the edit/), {
      target: { value: 'Remove the background' },
    })

    fireEvent.click(screen.getByRole('button', { name: /Edit Image/ }))
    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))

    const payload = generateMock.mock.calls[0][0]
    expect(payload.edit_model).toBe('default')
    expect(payload.adapter_hint).toBe('cloud-i2i-edit')
    expect(payload.instruction).toBe('Remove the background')
  })
})
