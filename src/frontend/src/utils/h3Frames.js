/**
 * MiniMax-H3 runs at a fixed 24 fps and snaps the frame count to the model's
 * 17k+5 grid (trained range ~124–362 frames, i.e. ~5.2–15.1s).
 *
 * Both I2V and T2V compute their payload frames before the H3 branch forces
 * fps=24, while the visible FPS selector is hidden for H3 and `fps` keeps its
 * saved/default value (16). Always derive H3 frames from the selected duration
 * at the fixed 24 fps so a 15s selection sends 362f instead of 16fps' 240f,
 * and clamp the result to the trained 124–362 frame range.
 */
export const H3_FPS = 24
export const H3_MIN_FRAMES = 124
export const H3_MIN_DURATION = 5
export const H3_MAX_FRAMES = 362
export const H3_MAX_DURATION = 15
export const H3_FRAME_STEP = 17
export const H3_FRAME_OFFSET = 5

const configNumber = (value, fallback) => {
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : fallback
}

const gridMod = (value, step) => ((value % step) + step) % step

export const h3FrameGrid = (config = {}) => {
  const fps = configNumber(config.fps, H3_FPS)
  const step = Math.max(1, configNumber(config.frame_step, H3_FRAME_STEP))
  const offset = Math.max(0, configNumber(config.frame_offset, H3_FRAME_OFFSET))
  const minFrames = configNumber(config.min_frames, H3_MIN_FRAMES)
  const maxFrames = configNumber(config.max_frames, H3_MAX_FRAMES)
  const gridMin = minFrames + gridMod(offset - minFrames, step)
  const gridMax = maxFrames - gridMod(maxFrames - offset, step)
  return {
    fps,
    step,
    offset,
    min: configNumber(config.min_grid_frames, gridMin),
    max: configNumber(config.max_grid_frames, gridMax),
  }
}

export const snapH3Frames = (n, config = {}) => {
  const { step, offset, min } = h3FrameGrid(config)
  if (!Number.isFinite(n)) return min
  let f = Math.max(1, Math.ceil(n))
  while (gridMod(f - offset, step) !== 0) f += 1
  return f
}

// Clamp to the grid-aligned configured range (default 124–362 frames).
export const h3FramesForDuration = (duration, config = {}) => {
  const grid = h3FrameGrid(config)
  if (!Number.isFinite(duration)) return grid.min
  return Math.min(grid.max, Math.max(grid.min, snapH3Frames(duration * grid.fps, config)))
}
