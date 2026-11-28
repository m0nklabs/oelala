/** Tests for the viewport-gated video playback component. */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, act, fireEvent } from '@testing-library/react'
import AutoPlayVideo from '../AutoPlayVideo'

let observerCallback

let observerCount = 0
let lastObserverOptions

class MockIntersectionObserver {
  // Mirrors the real constructor signature: the component passes options, and
  // the mock must accept them (and keep them, for assertions) rather than
  // trailing them.
  constructor(callback, options = {}) {
    observerCount += 1
    observerCallback = callback
    this.options = options
    lastObserverOptions = options
    this.observe = vi.fn()
    this.disconnect = vi.fn()
    this.unobserve = vi.fn()
  }
}

const mediaEl = () => document.querySelector('video')

beforeEach(() => {
  // jsdom does not implement media playback: make play/pause observable and keep
  // the element's paused flag consistent so the pause-when-leaving branch runs.
  HTMLMediaElement.prototype.play = vi.fn(function () {
    Object.defineProperty(this, 'paused', { value: false, writable: true, configurable: true })
    return Promise.resolve()
  })
  HTMLMediaElement.prototype.load = vi.fn()
  HTMLMediaElement.prototype.pause = vi.fn(function () {
    Object.defineProperty(this, 'paused', { value: true, writable: true, configurable: true })
  })
  global.IntersectionObserver = MockIntersectionObserver
  observerCallback = undefined
  observerCount = 0
  lastObserverOptions = undefined
})

afterEach(() => {
  vi.restoreAllMocks()
  delete global.IntersectionObserver
})

describe('AutoPlayVideo', () => {
  it('defaults to playing exactly when the clip is visible (rootMargin 0)', () => {
    render(<AutoPlayVideo src="blob:clip" />)
    expect(lastObserverOptions.rootMargin).toBe('0px')
    expect(lastObserverOptions.threshold).toBe(0.01)
  })

  it('starts paused and downloads nothing before it is seen', () => {
    render(<AutoPlayVideo src="blob:clip" />)
    expect(mediaEl().getAttribute('preload')).toBe('none')
    expect(mediaEl().play).not.toHaveBeenCalled()
  })

  it('plays when it scrolls into view', () => {
    render(<AutoPlayVideo src="blob:clip" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().play).toHaveBeenCalled()
    expect(mediaEl().getAttribute('preload')).toBe('metadata')
  })

  it('pauses when it leaves the viewport', () => {
    render(<AutoPlayVideo src="blob:clip" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    act(() => observerCallback([{ isIntersecting: false }]))
    expect(mediaEl().pause).toHaveBeenCalled()
  })

  it('replays when scrolled back into view', () => {
    render(<AutoPlayVideo src="blob:clip" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    act(() => observerCallback([{ isIntersecting: false }]))
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().play).toHaveBeenCalledTimes(2)
  })

  it('re-observes when a new source replaces the current clip', () => {
    // Output Panel reuses one player per tool: a finished job swaps `src` in place,
    // which produces no intersection change. Re-observing must restart playback.
    const { rerender } = render(<AutoPlayVideo src="blob:first" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().play).toHaveBeenCalledTimes(1)

    rerender(<AutoPlayVideo src="blob:second" />)
    expect(observerCount).toBe(2)                       // fresh observer for the new clip
    act(() => observerCallback([{ isIntersecting: true }]))   // its initial callback
    expect(mediaEl().play).toHaveBeenCalledTimes(2)
  })

  it('acts on the last entry of a batched callback', () => {
    // A delayed callback can deliver several entries at once; the last one is the
    // current state, so entering-then-leaving in one batch must end paused.
    render(<AutoPlayVideo src="blob:clip" />)
    act(() => observerCallback([{ isIntersecting: true }, { isIntersecting: false }]))
    expect(mediaEl().play).not.toHaveBeenCalled()
    expect(mediaEl().pause).not.toHaveBeenCalled()   // never started, nothing to pause
  })

  it('starts playing when the batch ends while visible', () => {
    render(<AutoPlayVideo src="blob:clip" />)
    act(() => observerCallback([{ isIntersecting: false }, { isIntersecting: true }]))
    expect(mediaEl().play).toHaveBeenCalledTimes(1)
  })

  it('pauses on unmount', () => {
    const { unmount } = render(<AutoPlayVideo src="blob:clip" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    const video = mediaEl()
    unmount()
    expect(video.pause).toHaveBeenCalled()
  })

  it('does not autoplay when the user prefers reduced motion', () => {
    window.matchMedia = vi.fn().mockReturnValue({ matches: true, addListener: vi.fn(), removeListener: vi.fn() })
    render(<AutoPlayVideo src="blob:clip" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().play).not.toHaveBeenCalled()
    expect(mediaEl().getAttribute('preload')).toBe('metadata')
    delete window.matchMedia
  })

  it('does not call load() after play() on the first view (that would abort playback)', () => {
    render(<AutoPlayVideo src="blob:clip" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().play).toHaveBeenCalledTimes(1)
    expect(mediaEl().load).not.toHaveBeenCalled()
  })

  it('keeps a pause the user chose when the clip scrolls back into view', () => {
    render(<AutoPlayVideo src="blob:clip" controls />)
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().play).toHaveBeenCalledTimes(1)
    act(() => { fireEvent.pause(mediaEl()) })
    act(() => observerCallback([{ isIntersecting: false }]))
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().play).toHaveBeenCalledTimes(1)
  })

  it('does not let a pause on the previous clip silence the replacement', () => {
    // The Output Panel reuses one player for a new result; state from the old clip must not
    // carry over or the fresh result sits paused.
    const { rerender } = render(<AutoPlayVideo src="blob:first" controls />)
    act(() => observerCallback([{ isIntersecting: true }]))
    act(() => { fireEvent.pause(mediaEl()) })
    expect(mediaEl().play).toHaveBeenCalledTimes(1)

    rerender(<AutoPlayVideo src="blob:second" controls />)
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().play).toHaveBeenCalledTimes(2)
  })

  it('clears the reduced-motion load flag when the src changes', () => {
    window.matchMedia = vi.fn().mockReturnValue({ matches: true, addListener: vi.fn(), removeListener: vi.fn() })
    const { rerender } = render(<AutoPlayVideo src="blob:first" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().load).toHaveBeenCalledTimes(1)

    rerender(<AutoPlayVideo src="blob:second" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    // the new clip is loaded once for its own frame, not stuck on the old flag
    expect(mediaEl().load).toHaveBeenCalledTimes(2)
    delete window.matchMedia
  })

  it('does not treat our own async pause event as a user pause', () => {
    // The browser delivers `pause` asynchronously, so the event lands after the component
    // has scrolled the clip out. It must not latch the clip as user-paused, or a grid clip
    // freezes forever after its first scroll-out.
    render(<AutoPlayVideo src="blob:clip" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().play).toHaveBeenCalledTimes(1)

    act(() => observerCallback([{ isIntersecting: false }]))
    act(() => { fireEvent.pause(mediaEl()) })     // the late event our own pause() caused
    act(() => observerCallback([{ isIntersecting: true }]))

    expect(mediaEl().play).toHaveBeenCalledTimes(2)
  })

  it('still fetches the metadata under reduced motion, so the frame is not blank', () => {
    // play() is what normally resumes a deferred load; without it the element must be
    // asked explicitly, or a reduced-motion user sees an empty box with no duration.
    window.matchMedia = vi.fn().mockReturnValue({ matches: true, addListener: vi.fn(), removeListener: vi.fn() })
    render(<AutoPlayVideo src="blob:clip" />)
    act(() => observerCallback([{ isIntersecting: true }]))
    expect(mediaEl().load).toHaveBeenCalled()
    delete window.matchMedia
  })

  it('degrades to plain autoplay when IntersectionObserver is unavailable', () => {
    delete global.IntersectionObserver
    render(<AutoPlayVideo src="blob:clip" />)
    expect(mediaEl()).toBeTruthy()
    expect(mediaEl().play).toHaveBeenCalledTimes(1)
    expect(mediaEl().getAttribute('preload')).toBe('metadata')
  })

  it('still respects reduced motion in that fallback', () => {
    delete global.IntersectionObserver
    window.matchMedia = vi.fn().mockReturnValue({ matches: true, addListener: vi.fn(), removeListener: vi.fn() })
    render(<AutoPlayVideo src="blob:clip" />)
    expect(mediaEl().play).not.toHaveBeenCalled()
    expect(mediaEl().getAttribute('preload')).toBe('metadata')
    delete window.matchMedia
  })

  it('honours muted={false} for surfaces that want sound', () => {
    render(<AutoPlayVideo src="blob:clip" muted={false} controls />)
    expect(mediaEl().muted).toBe(false)
  })

  it('forwards media attributes', () => {
    render(<AutoPlayVideo src="blob:clip" className="thumb" style={{ objectFit: 'cover' }} controls />)
    const video = mediaEl()
    expect(video.className).toBe('thumb')
    expect(video.getAttribute('controls')).not.toBeNull()
    expect(video.muted).toBe(true)
    expect(video.loop).toBe(true)
  })
})
