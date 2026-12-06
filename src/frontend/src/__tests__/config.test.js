import { describe, expect, it, vi } from 'vitest'

/**
 * `config.js` picks its URLs from `window.location.hostname` at import time, so each case has to
 * reset the modules and re-import with a stubbed hostname.
 */
async function loadConfigFor(hostname) {
  vi.resetModules()
  const original = window.location
  Object.defineProperty(window, 'location', {
    configurable: true,
    value: { ...original, hostname },
  })
  try {
    return await import('../config.js')
  } finally {
    Object.defineProperty(window, 'location', { configurable: true, value: original })
  }
}

describe('backend base URL', () => {
  it('treats the apex as production', async () => {
    const { BACKEND_BASE } = await loadConfigFor('oelala.xyz')
    expect(BACKEND_BASE).toBe('https://api.oelala.xyz')
  })

  // The bug this pins: with `hostname === 'oelala.xyz'` a www visitor got http://localhost:7998.
  it('treats www as production', async () => {
    const { BACKEND_BASE } = await loadConfigFor('www.oelala.xyz')
    expect(BACKEND_BASE).toBe('https://api.oelala.xyz')
  })

  it('treats a loopback host as local', async () => {
    const { BACKEND_BASE } = await loadConfigFor('localhost')
    expect(BACKEND_BASE).toBe('http://localhost:7998')
  })

  // A lookalike domain must not be handed the production API.
  it('does not treat a lookalike domain as production', async () => {
    const { BACKEND_BASE } = await loadConfigFor('oelala.xyz.example.com')
    expect(BACKEND_BASE).toBe('http://localhost:7998')
  })
})
