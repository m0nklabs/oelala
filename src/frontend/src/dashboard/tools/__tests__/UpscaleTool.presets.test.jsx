/** Video upscale presets no longer advertise the removed SeedVR2 quality tier (#490). */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'

const { generateMock } = vi.hoisted(() => ({ generateMock: vi.fn() }))

vi.mock('../../../contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'user-1' }, requestLogin: vi.fn() }),
}))
vi.mock('../../../hooks/useGeneration', () => ({
  default: () => ({ generate: generateMock, loading: false, error: null }),
}))
vi.mock('../../../components/InfoTooltip', () => ({ default: () => null }))
vi.mock('../../../config', () => ({ DEBUG: false }))

import UpscaleTool from '../UpscaleTool'

const uploadVideo = (container) => {
  const input = container.querySelector('input[type="file"]')
  fireEvent.change(input, {
    target: { files: [new File(['video'], 'clip.mp4', { type: 'video/mp4' })] },
  })
}

describe('UpscaleTool video presets', () => {
  beforeEach(() => {
    localStorage.clear()
    generateMock.mockReset()
    generateMock.mockResolvedValue({ prompt_id: 'prompt-490', credits_used: 15 })
  })

  it('only offers the fast and balanced presets', () => {
    const { container } = render(<UpscaleTool />)
    uploadVideo(container)

    expect(screen.getByRole('button', { name: /Fast/ })).toBeTruthy()
    expect(screen.getByRole('button', { name: /Balanced/ })).toBeTruthy()
    expect(screen.queryByText('SeedVR2 3B — best quality')).toBeNull()
    expect(screen.queryByRole('button', { name: /Quality/ })).toBeNull()
  })

  it('coerces a stale saved quality setting to balanced before submitting', async () => {
    localStorage.setItem(
      'oelala_settings_upscale',
      JSON.stringify({ videoPreset: 'quality', scale: 2 })
    )
    const { container } = render(<UpscaleTool />)
    uploadVideo(container)

    const balanced = screen.getByRole('button', { name: /Balanced/ })
    expect(balanced.className).toContain('active')
    fireEvent.click(screen.getByRole('button', { name: /Upscale Video/ }))

    await waitFor(() => expect(generateMock).toHaveBeenCalledTimes(1))
    expect(generateMock.mock.calls[0][0].upscale_preset).toBe('balanced')
  })
})
