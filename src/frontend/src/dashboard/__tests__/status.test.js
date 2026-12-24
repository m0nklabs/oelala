import { describe, expect, it } from 'vitest'

import { describeHealth } from '../status'

describe('dashboard health status', () => {
  it('shows the backend connected while ComfyUI is offline', () => {
    const status = describeHealth({
      status: 'healthy',
      version: '1.0.1',
      comfyui_available: false,
    })
    expect(status.backendConnected).toBe(true)
    expect(status.backendLabel).toBe('Connected')
    expect(status.backendTitle).toBe('Backend v1.0.1')
    expect(status.comfyuiAvailable).toBe(false)
    expect(status.comfyuiLabel).toBe('ComfyUI offline')
  })

  it('shows ComfyUI available when its component flag is true', () => {
    const status = describeHealth({ status: 'healthy', comfyui_available: true })
    expect(status.comfyuiAvailable).toBe(true)
    expect(status.comfyuiLabel).toBe('ComfyUI')
  })

  it('does not show a connected ComfyUI dot when the backend is not healthy', () => {
    const status = describeHealth({ status: 'degraded', comfyui_available: true })
    expect(status.backendConnected).toBe(false)
    expect(status.comfyuiAvailable).toBe(false)
    expect(status.comfyuiLabel).toBe('ComfyUI unknown')
    expect(status.comfyuiTitle).toContain('backend unreachable')
  })

  it('shows disconnected only when no health response arrived', () => {
    const status = describeHealth(null)
    expect(status.backendConnected).toBe(false)
    expect(status.backendLabel).toBe('Disconnected')
    expect(status.comfyuiAvailable).toBe(false)
    expect(status.comfyuiLabel).toBe('ComfyUI unknown')
    expect(status.comfyuiTitle).not.toContain('still available')
    expect(status.comfyuiTitle).toContain('unavailable')
  })
})
