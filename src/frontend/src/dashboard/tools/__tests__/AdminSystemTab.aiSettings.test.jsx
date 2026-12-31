/** Admin System AI tab: empty model defaults init to the first route and listing failures show. */
import { describe, expect, it, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

const { apiFetchMock, authState } = vi.hoisted(() => ({
  apiFetchMock: vi.fn(),
  authState: { session: { access_token: 'test' }, isAdmin: true },
}))

vi.mock('../../../api', () => ({
  apiFetch: (...args) => apiFetchMock(...args),
}))
vi.mock('../../../contexts/AuthContext', () => ({
  useAuth: () => authState,
}))

import AdminSystemTab from '../AdminSystemTab'

const jsonResponse = (body) => ({ ok: true, status: 200, json: async () => body })

const AI_SETTINGS = {
  prompt_system: 'You are a prompt writer.',
  llm_model: '',
  h3_prompt_model: '',
  vision_model: '',
  default_llm_model: '',
  default_h3_prompt_model: '',
  default_vision_model: '',
  available_models: ['enh-route', 'prompt-route', 'vision-route'],
  available_llm_models: ['enh-route'],
  available_prompt_models: ['prompt-route'],
  available_vision_models: ['vision-route'],
  models_error: null,
}

const installApi = (aiSettings) => {
  apiFetchMock.mockImplementation(async (url, options = {}) => {
    if (url === '/api/admin/ai-settings') {
      if (options.method === 'POST') {
        return jsonResponse({ success: true, settings: JSON.parse(options.body) })
      }
      return jsonResponse(aiSettings)
    }
    if (url.startsWith('/api/admin/system/')) return jsonResponse({})
    throw new Error(`unexpected apiFetch ${url}`)
  })
}

const openAiTab = async () => {
  render(<AdminSystemTab />)
  fireEvent.click(await screen.findByRole('button', { name: /AI Settings/ }))
  await screen.findByText('🤖 Guardian Models')
}

describe('AdminSystemTab AI settings', () => {
  beforeEach(() => {
    apiFetchMock.mockReset()
    vi.stubGlobal('alert', vi.fn())
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('initializes empty model fields to the first available route and saves them', async () => {
    installApi(AI_SETTINGS)
    await openAiTab()

    expect(screen.getByDisplayValue('prompt-route')).toBeInTheDocument()
    expect(screen.getByDisplayValue('vision-route')).toBeInTheDocument()
    expect(screen.getByDisplayValue('enh-route')).toBeInTheDocument()

    const save = screen.getByRole('button', { name: 'Save Changes' })
    expect(save).toBeEnabled()
    fireEvent.click(save)
    await waitFor(() => {
      expect(
        apiFetchMock.mock.calls.some(
          ([url, options]) =>
            url === '/api/admin/ai-settings' && options?.method === 'POST'
        )
      ).toBe(true)
    })
    const [, options] = apiFetchMock.mock.calls.find(
      ([url, opts]) => url === '/api/admin/ai-settings' && opts?.method === 'POST'
    )
    expect(JSON.parse(options.body)).toEqual({
      llm_model: 'enh-route',
      h3_prompt_model: 'prompt-route',
      vision_model: 'vision-route',
    })
  })

  it('shows the Guardian model listing error in the AI tab', async () => {
    installApi({
      ...AI_SETTINGS,
      available_llm_models: [],
      available_prompt_models: [],
      available_vision_models: [],
      models_error: 'Guardian model listing failed (HTTP 502).',
    })
    await openAiTab()

    expect(screen.getByRole('alert')).toHaveTextContent(
      'Guardian model listing failed (HTTP 502).'
    )
  })
})
