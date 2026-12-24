import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('../../api', () => ({ apiFetch: vi.fn() }))

import { apiFetch } from '../../api'
import useGeneration from '../useGeneration'

describe('useGeneration error surfacing', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('rejects with the API error detail so the tool can display it', async () => {
    apiFetch.mockResolvedValue({
      ok: false,
      status: 400,
      json: async () => ({
        detail: "Requested adapter 'ltx23-cloud-i2v' not found",
      }),
    })
    const { result } = renderHook(() => useGeneration())

    let caught
    await act(async () => {
      try {
        await result.current.generate({ operation: 'generate', target_type: 'video' })
      } catch (e) {
        caught = e
      }
    })

    expect(caught).toBeInstanceOf(Error)
    expect(caught.message).toContain("Requested adapter 'ltx23-cloud-i2v' not found")
    expect(result.current.error).toContain("Requested adapter 'ltx23-cloud-i2v' not found")
  })

  it('returns null on abort without throwing', async () => {
    const abort = new Error('aborted')
    abort.name = 'AbortError'
    apiFetch.mockRejectedValue(abort)
    const { result } = renderHook(() => useGeneration())

    let value
    await act(async () => {
      value = await result.current.generate({ operation: 'generate', target_type: 'image' })
    })

    expect(value).toBeNull()
    expect(result.current.error).toBeNull()
  })
})
