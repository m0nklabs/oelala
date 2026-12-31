/** Prompt Generator: Compare selection keeps every checked active model. */
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

const { apiFetchMock } = vi.hoisted(() => ({ apiFetchMock: vi.fn() }))

vi.mock('../../../api', () => ({
  apiFetch: (...args) => apiFetchMock(...args),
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
vi.mock('../../../components/CameraMotionSelector', () => ({
  default: () => null,
  getCameraMotionPrefix: () => '',
}))
vi.mock('../../../components/LLMQueueIndicator', () => ({ default: () => null }))

import PromptGeneratorTool from '../PromptGeneratorTool'

const jsonResponse = (body) => ({ ok: true, status: 200, json: async () => body })

const GUARDIAN_MODELS = {
  llm: {
    default: 'm1',
    models: [
      { id: 'm1', label: 'Model 1' },
      { id: 'm2', label: 'Model 2' },
      { id: 'm3', label: 'Model 3' },
      { id: 'm4', label: 'Model 4' },
      { id: 'm5', label: 'Model 5' },
    ],
  },
  prompt: { default: 'm1', models: [{ id: 'm1', label: 'Model 1' }] },
  vision: { default: 'm1', models: [{ id: 'm1', label: 'Model 1' }] },
}

describe('PromptGeneratorTool compare selection', () => {
  beforeEach(() => {
    apiFetchMock.mockReset()
    localStorage.clear()
    apiFetchMock.mockImplementation(async (url, options = {}) => {
      if (url === '/guardian/models') return jsonResponse(GUARDIAN_MODELS)
      if (url === '/generate-prompt/compare') {
        const { models } = JSON.parse(options.body)
        return jsonResponse({
          jobs: models.map((model) => ({
            model,
            result: { prompt: `prompt for ${model}` },
          })),
        })
      }
      throw new Error(`unexpected apiFetch ${url}`)
    })
  })

  it('requests a fourth ticked active model instead of silently dropping it', async () => {
    render(<PromptGeneratorTool />)
    await screen.findByRole('option', { name: 'Model 1' })
    fireEvent.change(screen.getByRole('textbox'), {
      target: { value: 'A cat on a roof at sunrise' },
    })

    fireEvent.click(
      screen.getByRole('checkbox', { name: /Compare models/ })
    )
    const fourth = await screen.findByRole('checkbox', { name: 'Model 4' })
    expect(screen.getByRole('checkbox', { name: 'Model 1' })).toBeChecked()
    expect(screen.getByRole('checkbox', { name: 'Model 2' })).toBeChecked()

    fireEvent.click(fourth)
    expect(fourth).toBeChecked()

    const fifth = screen.getByRole('checkbox', { name: 'Model 5' })
    fireEvent.click(fifth)
    expect(fifth).not.toBeChecked()

    fireEvent.click(screen.getByRole('button', { name: /Compare 3 models/ }))
    await waitFor(() => {
      expect(
        apiFetchMock.mock.calls.some(
          ([url]) => url === '/generate-prompt/compare'
        )
      ).toBe(true)
    })
    const [, options] = apiFetchMock.mock.calls.find(
      ([url]) => url === '/generate-prompt/compare'
    )
    expect(JSON.parse(options.body).models).toEqual(['m1', 'm2', 'm4'])
  })
})
