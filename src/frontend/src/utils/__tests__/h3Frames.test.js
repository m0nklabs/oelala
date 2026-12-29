import { describe, expect, it } from 'vitest'
import { H3_FPS, snapH3Frames, h3FramesForDuration } from '../h3Frames'

describe('MiniMax-H3 frame grid', () => {
  it('runs at a fixed 24 fps', () => {
    expect(H3_FPS).toBe(24)
  })

  it.each([
    [5, 124],
    [10, 243],
    [15, 362],
  ])('maps %is to %if on the 17k+5 grid', (duration, expected) => {
    expect(h3FramesForDuration(duration)).toBe(expected)
  })

  it('snaps values to the nearest grid frame at or above n', () => {
    expect(snapH3Frames(120)).toBe(124)
    expect(snapH3Frames(240)).toBe(243)
    expect(snapH3Frames(360)).toBe(362)
    expect(snapH3Frames(1)).toBe(5)
  })
})
