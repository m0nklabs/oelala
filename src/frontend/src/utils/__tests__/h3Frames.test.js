import { describe, expect, it } from 'vitest'
import {
  H3_FPS,
  H3_MAX_DURATION,
  H3_MAX_FRAMES,
  H3_MIN_DURATION,
  H3_MIN_FRAMES,
  snapH3Frames,
  h3FramesForDuration,
} from '../h3Frames'

describe('MiniMax-H3 frame grid', () => {
  it('runs at a fixed 24 fps with a 5–15s / 124–362f trained range', () => {
    expect(H3_FPS).toBe(24)
    expect(H3_MIN_DURATION).toBe(5)
    expect(H3_MIN_FRAMES).toBe(124)
    expect(H3_MAX_DURATION).toBe(15)
    expect(H3_MAX_FRAMES).toBe(362)
  })

  it.each([
    [3, 124],
    [4, 124],
    [5, 124],
    [5.1, 124],
    [10, 243],
    [15, 362],
    [15.1, 362],
    [16, 362],
    [20, 362],
  ])('maps %is to %if on the 17k+5 grid', (duration, expected) => {
    expect(h3FramesForDuration(duration)).toBe(expected)
  })

  it('snaps values to the nearest grid frame at or above n', () => {
    expect(snapH3Frames(120)).toBe(124)
    expect(snapH3Frames(122.4)).toBe(124)
    expect(snapH3Frames(240.1)).toBe(243)
    expect(snapH3Frames(360)).toBe(362)
    expect(snapH3Frames(1)).toBe(5)
  })

  it.each([NaN, Infinity, -Infinity])(
    'falls back safely for non-finite input (%s)',
    (value) => {
      expect(snapH3Frames(value)).toBe(124)
      expect(h3FramesForDuration(value)).toBe(124)
    }
  )
})
