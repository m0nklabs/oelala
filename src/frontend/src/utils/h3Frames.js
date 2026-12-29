/**
 * MiniMax-H3 runs at a fixed 24 fps and snaps the frame count to the model's
 * 17k+5 grid (trained range ~124–362 frames, i.e. ~5.2–15.1s).
 *
 * Both I2V and T2V compute their payload frames before the H3 branch forces
 * fps=24, while the visible FPS selector is hidden for H3 and `fps` keeps its
 * saved/default value (16). Always derive H3 frames from the selected duration
 * at the fixed 24 fps so a 15s selection sends 362f instead of 16fps' 240f.
 */
export const H3_FPS = 24

export const snapH3Frames = (n) => {
  let f = Math.max(5, n)
  while (f % 17 !== 5) f += 1
  return f
}

export const h3FramesForDuration = (duration) => snapH3Frames(duration * H3_FPS)
