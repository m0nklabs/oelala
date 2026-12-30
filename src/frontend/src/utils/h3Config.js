/**
 * Runtime MiniMax-H3 configuration.
 *
 * The backend exposes the effective values via GET /v2/h3/config; these
 * defaults only cover first render and older backends. Do not branch on
 * hardcoded limits elsewhere in the tool.
 */
export const DEFAULT_H3_CONFIG = {
  fps: 24,
  frame_step: 17,
    frame_offset: 5,
    min_frames: 124,
    max_frames: 362,
    min_grid_frames: 124,
    max_grid_frames: 362,
  min_scene_seconds: 5,
  max_scene_seconds: 15,
  default_scene_seconds: 5,
  default_prompt:
    'Use the provided reference media to generate the target video; keep identities, motion, camera and sound coherent.',
  min_scenes: 2,
  max_scenes: 8,
  max_reference_images: 9,
  max_reference_videos: 3,
  max_reference_audios: 3,
  max_reference_total: 12,
  max_reference_total_bytes: 256 * 1024 * 1024,
  max_reference_raw_bytes: 190 * 1024 * 1024,
  sequence_status_poll_seconds: 3,
  credit_tiers: {
    local: [{ max_frames: null, credits: 0 }],
    cloud: [
      { max_frames: 124, credits: 5 },
      { max_frames: 210, credits: 8 },
      { max_frames: null, credits: 15 },
    ],
  },
}

const normalizeTiers = (tiers, fallback) => {
  if (!Array.isArray(tiers) || tiers.length === 0) return fallback
  return tiers
    .filter((tier) => tier && typeof tier === 'object')
    .map((tier) => ({
      max_frames:
        tier.max_frames === null || tier.max_frames === undefined
          ? null
          : Number(tier.max_frames),
      credits: Math.max(0, Number(tier.credits) || 0),
    }))
}

export const mergeH3Config = (raw) => {
  const source = raw && typeof raw === 'object' ? raw : {}
  const tiers =
    source.credit_tiers && typeof source.credit_tiers === 'object'
      ? source.credit_tiers
      : {}
  return {
    ...DEFAULT_H3_CONFIG,
    ...source,
    credit_tiers: {
      local: normalizeTiers(tiers.local, DEFAULT_H3_CONFIG.credit_tiers.local),
      cloud: normalizeTiers(tiers.cloud, DEFAULT_H3_CONFIG.credit_tiers.cloud),
    },
  }
}

export const h3CreditCost = (tiers, frames) => {
  if (!Array.isArray(tiers)) return 0
  for (const tier of tiers) {
    if (tier.max_frames === null || Number(frames) <= Number(tier.max_frames)) {
      return Math.max(0, Number(tier.credits) || 0)
    }
  }
  return 0
}

export const h3ModeIsFree = (tiers) =>
  !Array.isArray(tiers) || tiers.every((tier) => Number(tier.credits) === 0)

export const h3SceneDurationOptions = (config) => {
  const min = Math.ceil(Number(config.min_scene_seconds))
  const max = Math.floor(Number(config.max_scene_seconds))
  const options = []
  if (Number.isFinite(min) && Number.isFinite(max) && max >= min) {
    for (let seconds = min; seconds <= max; seconds += 1) {
      options.push(seconds)
    }
  }
  const fallback = Number(config.default_scene_seconds)
  if (Number.isFinite(fallback) && !options.includes(fallback)) {
    options.push(fallback)
  }
  if (options.length === 0) options.push(5)
  return options.sort((a, b) => a - b)
}
