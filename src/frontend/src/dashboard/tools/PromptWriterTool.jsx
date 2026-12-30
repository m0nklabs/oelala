import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  Check,
  CheckCircle2,
  ChevronDown,
  Copy,
  Film,
  Image as ImageIcon,
  Loader2,
  Music,
  PenLine,
  RefreshCw,
  Send,
  Trash2,
  Video,
  Wand2,
} from 'lucide-react'
import { apiFetch, uploadUserMedia } from '../../api'
import { getMediaUrl } from '../../config'
import { TOOL_IDS } from '../nav'

const POLL_INTERVAL_MS = 1000
const MIN_DURATION_S = 1
const FALLBACK_MAX_DURATION_S = 15
const FALLBACK_DURATION_S = 5

const FAMILY_LABELS = {
  h3_video: 'H3 Video',
  h3_image: 'H3 Image',
  sequence: 'Sequence',
  music3: 'Music 3',
  music: 'Music 3',
}
const FAMILY_ORDER = ['h3_video', 'h3_image', 'sequence', 'music3', 'music']
const FAMILY_ICONS = {
  h3_video: Video,
  h3_image: ImageIcon,
  sequence: Film,
  music3: Music,
  music: Music,
}

const MEDIA_ORDER = ['image', 'video', 'audio']
const MEDIA_CONFIG = {
  image: {
    singular: 'image',
    plural: 'images',
    accept: 'image/*',
    uploadType: 'images',
    maxKey: 'max_images',
    tag: 'Picture',
    icon: ImageIcon,
  },
  video: {
    singular: 'video',
    plural: 'videos',
    accept: 'video/*',
    uploadType: 'videos',
    maxKey: 'max_videos',
    tag: 'Video',
    icon: Video,
  },
  audio: {
    singular: 'audio',
    plural: 'audio',
    accept: 'audio/*',
    uploadType: 'audio',
    maxKey: 'max_audios',
    tag: 'Audio',
    icon: Music,
  },
}

const ROLE_OPTIONS = [
  { value: '', label: 'No role' },
  { value: 'subject', label: 'Subject' },
  { value: 'setting', label: 'Setting' },
  { value: 'motion', label: 'Motion' },
  { value: 'camera', label: 'Camera' },
  { value: 'style', label: 'Style' },
  { value: 'sound', label: 'Sound' },
]

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

function normalizeFamily(family) {
  return String(family || '')
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_')
}

function familyLabel(key) {
  if (!key) return 'Other modes'
  if (FAMILY_LABELS[key]) return FAMILY_LABELS[key]
  return key
    .split('_')
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ')
}

async function readErrorDetail(res, fallback) {
  try {
    const data = await res.json()
    if (typeof data?.detail === 'string') return data.detail
    if (data?.detail && typeof data.detail === 'object') {
      if (typeof data.detail.error === 'string') return data.detail.error
      return JSON.stringify(data.detail)
    }
    if (typeof data?.error === 'string') return data.error
    if (typeof data?.message === 'string') return data.message
  } catch {
    // Error body was not JSON; use the fallback below.
  }
  return fallback
}

function clampDuration(value, maxDuration) {
  const numeric = Number(value)
  const safeMax = Number.isFinite(maxDuration) && maxDuration > 0 ? maxDuration : FALLBACK_MAX_DURATION_S
  if (!Number.isFinite(numeric)) return Math.min(FALLBACK_DURATION_S, safeMax)
  return Math.min(Math.max(MIN_DURATION_S, Math.round(numeric)), safeMax)
}

/**
 * H3 Prompt Writer — mode-driven prompt generation for H3 video/image,
 * sequence and Music 3, with reference media uploads and an editable result.
 *
 * API contract (backend routes owned by the prompt-writer backend PR):
 *   GET  /v2/prompt-writer/modes
 *   POST /v2/prompt-writer/generate
 *   GET  /llm-job/{job_id}
 */
export default function PromptWriterTool({ onSendToTool, pollIntervalMs = POLL_INTERVAL_MS }) {
  const mountedRef = useRef(true)
  const copyTimerRef = useRef(null)
  const refIdRef = useRef(0)
  const objectUrlsRef = useRef(new Set())
  const briefRef = useRef(null)

  const [config, setConfig] = useState({
    maxDuration: FALLBACK_MAX_DURATION_S,
    aspectRatios: [],
    models: [],
    defaultModel: '',
  })
  const [modes, setModes] = useState([])
  const [modesLoading, setModesLoading] = useState(true)
  const [modesError, setModesError] = useState(null)
  const [modeId, setModeId] = useState('')
  const [brief, setBrief] = useState('')
  const [duration, setDuration] = useState(FALLBACK_DURATION_S)
  const [aspect, setAspect] = useState('')
  const [refs, setRefs] = useState([])
  const [model, setModel] = useState('')
  const [refineInstruction, setRefineInstruction] = useState('')
  const [loading, setLoading] = useState(false)
  const [queuePosition, setQueuePosition] = useState(null)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  const [promptText, setPromptText] = useState('')
  const [negativeText, setNegativeText] = useState('')
  const [copied, setCopied] = useState(false)
  const [sendMenuOpen, setSendMenuOpen] = useState(false)

  useEffect(() => {
    mountedRef.current = true
    const objectUrls = objectUrlsRef.current
    return () => {
      mountedRef.current = false
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
      for (const url of objectUrls) {
        if (typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(url)
      }
      objectUrls.clear()
    }
  }, [])

  const autoGrowBrief = useCallback(() => {
    const el = briefRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 84), 260)}px`
  }, [])

  useEffect(() => {
    autoGrowBrief()
  }, [brief, autoGrowBrief])

  const loadModes = useCallback(async () => {
    setModesLoading(true)
    setModesError(null)
    try {
      const res = await apiFetch('/v2/prompt-writer/modes')
      if (!res.ok) {
        const detail = await readErrorDetail(res, '')
        throw new Error(
          detail
            ? `Could not load the H3 Prompt Writer modes: ${detail}`
            : 'Could not load the H3 Prompt Writer modes.'
        )
      }
      const data = await res.json()
      const list = Array.isArray(data?.modes) ? data.modes.filter((mode) => mode && mode.id) : []
      if (!list.length) {
        throw new Error('No H3 Prompt Writer modes are configured on the backend.')
      }

      const aspects = Array.isArray(data.aspect_ratios) ? data.aspect_ratios.filter(Boolean) : []
      const rawMax = Number(data.max_duration_s)
      const maxDuration = Number.isFinite(rawMax) && rawMax > 0 ? rawMax : FALLBACK_MAX_DURATION_S
      const rawDefault = Number(data.default_duration_s)
      const defaultDuration = clampDuration(
        Number.isFinite(rawDefault) && rawDefault > 0 ? rawDefault : FALLBACK_DURATION_S,
        maxDuration
      )
      const modelList = Array.isArray(data.models)
        ? data.models.filter((entry) => entry && entry.id)
        : []
      const defaultModel = modelList.length ? (data.default_model || modelList[0].id) : ''

      if (!mountedRef.current) return
      setConfig({ maxDuration, aspectRatios: aspects, models: modelList, defaultModel })
      setModes(list)
      setModeId(list[0].id)
      setDuration(defaultDuration)
      setAspect(aspects[0] || '')
      setModel(defaultModel)
    } catch (err) {
      if (!mountedRef.current) return
      const message = err?.message || ''
      setModesError(
        message.startsWith('Could not load') || message.startsWith('No H3 Prompt Writer')
          ? message
          : `Could not load the H3 Prompt Writer modes. ${message || 'Check the backend connection and try again.'}`
      )
    } finally {
      if (mountedRef.current) setModesLoading(false)
    }
  }, [])

  useEffect(() => {
    loadModes()
  }, [loadModes])

  const currentMode = useMemo(
    () => modes.find((mode) => mode.id === modeId) || null,
    [modes, modeId]
  )

  const modeGroups = useMemo(() => {
    const groups = new Map()
    for (const mode of modes) {
      const key = normalizeFamily(mode.family) || 'other'
      if (!groups.has(key)) {
        groups.set(key, { id: key, label: familyLabel(key), modes: [] })
      }
      groups.get(key).modes.push(mode)
    }
    const list = [...groups.values()]
    const orderOf = (group) => {
      const index = FAMILY_ORDER.indexOf(group.id)
      return index === -1 ? Number.MAX_SAFE_INTEGER : index
    }
    return list
      .map((group, index) => ({ group, index }))
      .sort((a, b) => orderOf(a.group) - orderOf(b.group) || a.index - b.index)
      .map(({ group }) => group)
  }, [modes])

  const supportsDuration = Boolean(currentMode?.supports_duration)
  const supportsAspect = Boolean(currentMode?.supports_aspect)

  // Mode-driven reference limits and validation. References that the selected
  // mode does not accept are kept (so switching back restores them) but are
  // never sent in the request.
  const media = useMemo(() => {
    const maxByKind = {}
    for (const kind of MEDIA_ORDER) {
      const raw = currentMode ? currentMode[MEDIA_CONFIG[kind].maxKey] : 0
      const value = Number(raw)
      maxByKind[kind] = Number.isFinite(value) && value > 0 ? value : 0
    }
    const rawTotal = currentMode ? Number(currentMode.max_total) : 0
    const totalMax = Number.isFinite(rawTotal) && rawTotal > 0 ? rawTotal : null

    const counts = { image: 0, video: 0, audio: 0 }
    let acceptedTotal = 0
    for (const ref of refs) {
      if (counts[ref.kind] !== undefined) counts[ref.kind] += 1
      if (maxByKind[ref.kind] > 0) acceptedTotal += 1
    }

    const acceptedKinds = MEDIA_ORDER.filter((kind) => maxByKind[kind] > 0)
    let limitProblem = null
    for (const kind of acceptedKinds) {
      if (counts[kind] > maxByKind[kind]) {
        const excess = counts[kind] - maxByKind[kind]
        limitProblem = `${currentMode?.label || 'This mode'} allows at most ${maxByKind[kind]} ${MEDIA_CONFIG[kind].plural}. Remove ${excess} to continue.`
        break
      }
    }
    if (!limitProblem && totalMax !== null && acceptedTotal > totalMax) {
      limitProblem = `${currentMode?.label || 'This mode'} allows at most ${totalMax} references in total. Remove ${acceptedTotal - totalMax} to continue.`
    }

    const uploadingAccepted = refs.some(
      (ref) => maxByKind[ref.kind] > 0 && ref.status === 'uploading'
    )
    const readyImages = refs.some(
      (ref) => ref.kind === 'image' && ref.status === 'ready' && maxByKind.image > 0
    )
    const acceptedRefs = refs.filter((ref) => maxByKind[ref.kind] > 0)

    return {
      maxByKind,
      totalMax,
      counts,
      acceptedTotal,
      acceptedKinds,
      acceptedRefs,
      limitProblem,
      uploadingAccepted,
      readyImages,
      acceptsMedia: acceptedKinds.length > 0 || Boolean(currentMode?.requires_images),
    }
  }, [currentMode, refs])

  const tagMap = useMemo(() => {
    const counters = { image: 0, video: 0, audio: 0 }
    const map = {}
    for (const ref of refs) {
      counters[ref.kind] += 1
      map[ref.id] = `<${MEDIA_CONFIG[ref.kind].tag} ${counters[ref.kind]}>`
    }
    return map
  }, [refs])

  const sendTargets = useMemo(() => {
    const key = `${normalizeFamily(currentMode?.family)} ${currentMode?.id || ''}`.toLowerCase()
    if (key.includes('music') || key.includes('audio')) return []
    if (key.includes('image')) return [{ id: TOOL_IDS.TEXT_TO_IMAGE, label: 'Text to Image' }]
    if (key.includes('video') || key.includes('sequence')) {
      return [{ id: TOOL_IDS.TEXT_TO_VIDEO, label: 'Text to Video' }]
    }
    return [
      { id: TOOL_IDS.TEXT_TO_VIDEO, label: 'Text to Video' },
      { id: TOOL_IDS.TEXT_TO_IMAGE, label: 'Text to Image' },
    ]
  }, [currentMode])

  function handleSelectMode(nextId) {
    if (loading || nextId === modeId) return
    const next = modes.find((mode) => mode.id === nextId)
    if (!next) return
    setModeId(nextId)
    setError(null)
    setSendMenuOpen(false)
    setCopied(false)
    if (next.supports_duration) {
      setDuration((previous) => clampDuration(previous, config.maxDuration))
    }
    if (next.supports_aspect && config.aspectRatios.length && !config.aspectRatios.includes(aspect)) {
      setAspect(config.aspectRatios[0])
    }
  }

  function updateReference(id, patch) {
    setRefs((previous) => previous.map((ref) => (ref.id === id ? { ...ref, ...patch } : ref)))
  }

  function removeReference(id) {
    const target = refs.find((ref) => ref.id === id)
    if (target?.localPreview) {
      if (typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(target.localPreview)
      objectUrlsRef.current.delete(target.localPreview)
    }
    setRefs((previous) => previous.filter((ref) => ref.id !== id))
  }

  function moveReference(id, direction) {
    setRefs((previous) => {
      const index = previous.findIndex((ref) => ref.id === id)
      if (index === -1) return previous
      const nextIndex = index + direction
      if (nextIndex < 0 || nextIndex >= previous.length) return previous
      const next = [...previous]
      const [item] = next.splice(index, 1)
      next.splice(nextIndex, 0, item)
      return next
    })
  }

  async function uploadReference(kind, file) {
    const meta = MEDIA_CONFIG[kind]
    const id = `ref-${++refIdRef.current}`
    let localPreview = null
    if (kind === 'image' && typeof URL.createObjectURL === 'function') {
      try {
        localPreview = URL.createObjectURL(file)
        objectUrlsRef.current.add(localPreview)
      } catch {
        localPreview = null
      }
    }
    setRefs((previous) => [
      ...previous,
      {
        id,
        kind,
        name: file.name || `${meta.singular} reference`,
        role: '',
        url: '',
        status: 'uploading',
        progress: 0,
        localPreview,
      },
    ])
    try {
      const data = await uploadUserMedia(meta.uploadType, file, (progress) => {
        if (!mountedRef.current) return
        setRefs((previous) =>
          previous.map((ref) => (ref.id === id ? { ...ref, progress } : ref))
        )
      })
      if (!data || typeof data.url !== 'string' || !data.url) {
        throw new Error('upload did not return a media URL')
      }
      if (!mountedRef.current) return
      setRefs((previous) =>
        previous.map((ref) =>
          ref.id === id
            ? {
                ...ref,
                status: 'ready',
                url: data.url,
                name: data.filename || ref.name,
                progress: 100,
              }
            : ref
        )
      )
    } catch (err) {
      if (!mountedRef.current) return
      setRefs((previous) => previous.filter((ref) => ref.id !== id))
      if (localPreview) {
        if (typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(localPreview)
        objectUrlsRef.current.delete(localPreview)
      }
      setError(`Could not upload ${file.name || 'the file'}: ${err?.message || 'upload failed'}`)
    }
  }

  async function handleAddFiles(kind, fileList) {
    const files = Array.from(fileList || []).filter(Boolean)
    if (!files.length || loading || !currentMode) return
    setError(null)
    const meta = MEDIA_CONFIG[kind]
    const remainingKind = Math.max(0, media.maxByKind[kind] - media.counts[kind])
    const remainingTotal =
      media.totalMax === null ? Infinity : Math.max(0, media.totalMax - media.acceptedTotal)
    const capacity = Math.max(0, Math.min(remainingKind, remainingTotal))
    if (capacity <= 0) {
      setError(`${currentMode.label} does not accept more ${meta.plural}.`)
      return
    }
    const toUpload = files.slice(0, capacity)
    if (files.length > capacity) {
      setError(
        `Only ${capacity} more ${meta.plural} fit in ${currentMode.label}; ${files.length - capacity} were not added.`
      )
    }
    for (const file of toUpload) {
      await uploadReference(kind, file)
    }
  }

  function buildReferences() {
    return media.acceptedRefs
      .filter((ref) => ref.status === 'ready' && ref.url)
      .map((ref) => ({
        kind: ref.kind,
        url: ref.url,
        role: ref.role || null,
        name: ref.name?.trim() ? ref.name.trim() : null,
      }))
  }

  function validationProblem(isRefine) {
    if (!currentMode) return 'Choose a writing mode.'
    if (!brief.trim()) return 'Describe what you want in the creative brief.'
    if (media.limitProblem) return media.limitProblem
    if (media.uploadingAccepted) return 'Wait for the reference uploads to finish.'
    if (currentMode.requires_images && !media.readyImages) {
      return `${currentMode.label} needs at least one image reference.`
    }
    if (isRefine) {
      if (!result) return 'Generate a prompt before refining it.'
      if (!promptText.trim()) return 'There is no prompt to refine.'
      if (!refineInstruction.trim()) return 'Enter a refine instruction above first.'
    }
    return null
  }

  async function handleGenerate(isRefine = false) {
    if (loading) return
    const problem = validationProblem(isRefine)
    if (problem) {
      // The reference-limit warning is already rendered inline; avoid a
      // duplicate alert for the same message.
      if (problem !== media.limitProblem) setError(problem)
      return
    }
    setError(null)
    setLoading(true)
    setQueuePosition(null)
    setCopied(false)
    setSendMenuOpen(false)

    try {
      const payload = {
        mode: currentMode.id,
        brief: brief.trim(),
        duration_s: supportsDuration ? duration : null,
        aspect_ratio: supportsAspect ? aspect : null,
        references: buildReferences(),
        model: model || null,
        refine_instruction: isRefine ? refineInstruction.trim() : null,
        base_prompt: isRefine ? promptText.trim() : null,
      }
      const res = await apiFetch('/v2/prompt-writer/generate', {
        method: 'POST',
        body: JSON.stringify(payload),
      })
      if (!res.ok) {
        throw new Error((await readErrorDetail(res, '')) || 'Could not start prompt generation.')
      }
      const data = await res.json()
      if (!data?.job_id) throw new Error('Prompt generation did not return a job id.')
      if (typeof data.queue_position === 'number') setQueuePosition(data.queue_position)

      const interval =
        Number.isFinite(Number(pollIntervalMs)) && Number(pollIntervalMs) >= 0
          ? Number(pollIntervalMs)
          : POLL_INTERVAL_MS
      let finalResult = null
      while (mountedRef.current) {
        const pollRes = await apiFetch(`/llm-job/${data.job_id}`)
        if (!pollRes.ok) {
          throw new Error((await readErrorDetail(pollRes, '')) || 'Could not read the prompt job.')
        }
        const job = await pollRes.json()
        if (!mountedRef.current) return
        if (job.status === 'completed') {
          finalResult = job.result || {}
          break
        }
        if (job.status === 'failed') {
          throw new Error(job.error || 'Prompt generation failed.')
        }
        if (typeof job.queue_position === 'number') setQueuePosition(job.queue_position)
        await sleep(interval)
      }
      if (!mountedRef.current) return
      if (!finalResult) throw new Error('Prompt generation was cancelled.')

      const prompt = typeof finalResult.prompt === 'string' ? finalResult.prompt : ''
      const negative = typeof finalResult.negative_prompt === 'string' ? finalResult.negative_prompt : ''
      setResult({ ...finalResult, prompt, negative_prompt: negative })
      setPromptText(prompt)
      setNegativeText(negative)
      if (!prompt.trim()) setError('The prompt writer returned an empty prompt. Try again.')
    } catch (err) {
      if (mountedRef.current) setError(err?.message || 'Prompt generation failed.')
    } finally {
      if (mountedRef.current) {
        setLoading(false)
        setQueuePosition(null)
      }
    }
  }

  async function handleCopy() {
    if (!promptText.trim()) return
    try {
      await navigator.clipboard.writeText(promptText)
      setCopied(true)
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
      copyTimerRef.current = setTimeout(() => {
        if (mountedRef.current) setCopied(false)
      }, 1800)
    } catch {
      setError('Could not copy the prompt to the clipboard.')
    }
  }

  function handleSend(toolId) {
    if (!onSendToTool || !promptText.trim() || loading) return
    const workflow = { positive: promptText.trim() }
    if (negativeText.trim()) workflow.negative = negativeText.trim()
    onSendToTool(toolId, {
      item: {
        filename: `prompt-writer-${currentMode?.id || 'prompt'}.txt`,
        type: 'text',
      },
      workflow,
    })
    setSendMenuOpen(false)
  }

  if (modesLoading && modes.length === 0) {
    return (
      <div className="tool-container">
        <div className="grok-card pw-state" role="status">
          <Loader2 size={18} className="pw-spin" />
          <span>Loading H3 Prompt Writer modes…</span>
        </div>
        <style>{PW_STYLES}</style>
      </div>
    )
  }

  if (modesError && modes.length === 0) {
    return (
      <div className="tool-container">
        <div className="grok-card pw-state" role="alert">
          <AlertCircle size={18} />
          <div className="pw-state-body">
            <p>{modesError}</p>
            <button type="button" className="pw-action-btn" onClick={loadModes}>
              <RefreshCw size={14} />
              Retry
            </button>
          </div>
        </div>
        <style>{PW_STYLES}</style>
      </div>
    )
  }

  if (!currentMode) {
    return (
      <div className="tool-container">
        <div className="grok-card pw-state">
          <div className="pw-state-body">
            <p>No writing modes are available.</p>
            <button type="button" className="pw-action-btn" onClick={loadModes}>
              <RefreshCw size={14} />
              Reload modes
            </button>
          </div>
        </div>
        <style>{PW_STYLES}</style>
      </div>
    )
  }

  return (
    <div className="tool-container pw-tool">
      <div className="pw-intro">
        <div className="pw-intro-title">
          <PenLine size={16} aria-hidden="true" />
          <span>{currentMode.label}</span>
        </div>
        <p>
          Pick a writing mode, describe the brief and add reference media. The prompt is
          generated through Oelala&apos;s Guardian gateway, then you can edit, refine, copy
          and send it to a generation tool.
        </p>
      </div>

      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title">Writing mode</div>
        </div>
        {modeGroups.map((group) => {
          const GroupIcon = FAMILY_ICONS[group.id] || PenLine
          return (
            <div
              className="pw-mode-group"
              key={group.id}
              role="group"
              aria-label={group.label}
            >
              <div className="pw-mode-group-title">{group.label}</div>
              <div className="pw-mode-grid">
                {group.modes.map((mode) => (
                  <button
                    key={mode.id}
                    type="button"
                    className={`pw-mode-btn${mode.id === modeId ? ' active' : ''}`}
                    aria-pressed={mode.id === modeId}
                    onClick={() => handleSelectMode(mode.id)}
                    disabled={loading}
                  >
                    <GroupIcon size={14} aria-hidden="true" />
                    <span>{mode.label || mode.id}</span>
                  </button>
                ))}
              </div>
            </div>
          )
        })}
      </div>

      <div className="grok-card">
        <div className="grok-card-header">
          <label className="grok-card-title" htmlFor="pw-brief">
            Creative brief
          </label>
        </div>
        <textarea
          id="pw-brief"
          ref={briefRef}
          className="form-textarea pw-brief"
          placeholder="Describe the scene, characters, action, camera and sound…"
          value={brief}
          onChange={(event) => setBrief(event.target.value)}
          rows={3}
          disabled={loading}
        />
        <p className="pw-hint">
          Describe what you want to see and hear. The prompt writer turns this into a
          structured H3 prompt.
        </p>
      </div>

      {(supportsDuration || (supportsAspect && config.aspectRatios.length > 0)) && (
        <div className="grok-card">
          <div className="grok-card-header">
            <div className="grok-card-title">Format</div>
          </div>

          {supportsDuration && (
            <div className="pw-field">
              <div className="pw-field-head">
                <label htmlFor="pw-duration">Duration</label>
                <span className="pw-field-value">{duration}s</span>
              </div>
              <input
                id="pw-duration"
                type="range"
                className="form-range"
                min={MIN_DURATION_S}
                max={config.maxDuration}
                step={1}
                value={duration}
                onChange={(event) =>
                  setDuration(clampDuration(event.target.value, config.maxDuration))
                }
                disabled={loading}
              />
              <div className="pw-range-ends">
                <span>{MIN_DURATION_S}s</span>
                <span>{config.maxDuration}s</span>
              </div>
            </div>
          )}

          {supportsAspect && config.aspectRatios.length > 0 && (
            <div className="pw-field">
              <div className="pw-field-head">
                <span id="pw-aspect-label">Aspect ratio</span>
              </div>
              <div className="pw-chip-row" role="group" aria-labelledby="pw-aspect-label">
                {config.aspectRatios.map((ratio) => (
                  <button
                    key={ratio}
                    type="button"
                    className={`pw-chip${aspect === ratio ? ' active' : ''}`}
                    aria-pressed={aspect === ratio}
                    onClick={() => setAspect(ratio)}
                    disabled={loading}
                  >
                    {ratio}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {(media.acceptsMedia || refs.length > 0) && (
        <div className="grok-card">
          <div className="grok-card-header">
            <div className="grok-card-title">Reference media</div>
            {media.acceptedKinds.length > 0 && (
              <span className="pw-counts">
                {media.acceptedKinds
                  .map(
                    (kind) =>
                      `${media.counts[kind]}/${media.maxByKind[kind]} ${MEDIA_CONFIG[kind].plural}`
                  )
                  .join(' · ')}
                {media.totalMax !== null
                  ? ` · ${media.acceptedTotal}/${media.totalMax} total`
                  : ''}
              </span>
            )}
          </div>

          {currentMode.requires_images && (
            <p className="pw-hint pw-required">This mode requires at least one image reference.</p>
          )}

          {media.acceptedKinds.length > 0 ? (
            <div className="pw-add-row">
              {media.acceptedKinds.map((kind) => {
                const meta = MEDIA_CONFIG[kind]
                const Icon = meta.icon
                const remainingKind = Math.max(0, media.maxByKind[kind] - media.counts[kind])
                const remainingTotal =
                  media.totalMax === null
                    ? Infinity
                    : Math.max(0, media.totalMax - media.acceptedTotal)
                const atCapacity = loading || remainingKind <= 0 || remainingTotal <= 0
                return (
                  <label
                    key={kind}
                    className={`pw-add-btn${atCapacity ? ' disabled' : ''}`}
                    htmlFor={`pw-file-${kind}`}
                  >
                    <Icon size={14} aria-hidden="true" />
                    <span>Add {meta.plural}</span>
                    <input
                      id={`pw-file-${kind}`}
                      className="pw-file-input"
                      type="file"
                      accept={meta.accept}
                      multiple
                      aria-label={`Add ${meta.plural}`}
                      onChange={(event) => {
                        const files = event.target.files
                        handleAddFiles(kind, files)
                        event.target.value = ''
                      }}
                      disabled={atCapacity}
                    />
                  </label>
                )
              })}
            </div>
          ) : (
            refs.length > 0 && (
              <p className="pw-hint">
                This mode does not use reference media; saved references are kept for modes that
                do.
              </p>
            )
          )}

          {refs.length > 0 && (
            <ul className="pw-ref-list">
              {refs.map((ref, index) => {
                const meta = MEDIA_CONFIG[ref.kind]
                const Icon = meta.icon
                const tag = tagMap[ref.id]
                const unused = media.maxByKind[ref.kind] <= 0
                return (
                  <li key={ref.id} className={`pw-ref-row${unused ? ' unused' : ''}`}>
                    <div className="pw-ref-preview">
                      {ref.kind === 'image' && (ref.url || ref.localPreview) ? (
                        <img
                          src={ref.url ? getMediaUrl(ref.url) : ref.localPreview}
                          alt={ref.name || 'Image reference'}
                        />
                      ) : (
                        <Icon size={18} aria-hidden="true" />
                      )}
                    </div>
                    <div className="pw-ref-body">
                      <div className="pw-ref-top">
                        <span className="pw-ref-tag">{tag}</span>
                        {ref.status === 'uploading' ? (
                          <span className="pw-ref-uploading" role="status">
                            <Loader2 size={12} className="pw-spin" aria-hidden="true" />
                            Uploading {ref.progress ?? 0}%
                          </span>
                        ) : (
                          <input
                            className="form-input pw-ref-name"
                            aria-label={`Name for ${tag}`}
                            value={ref.name}
                            onChange={(event) =>
                              updateReference(ref.id, { name: event.target.value })
                            }
                            disabled={loading}
                          />
                        )}
                      </div>
                      <div className="pw-ref-controls">
                        <select
                          className="form-select pw-ref-role"
                          aria-label={`Role for ${tag}`}
                          value={ref.role}
                          onChange={(event) =>
                            updateReference(ref.id, { role: event.target.value })
                          }
                          disabled={loading}
                        >
                          {ROLE_OPTIONS.map((option) => (
                            <option key={option.value} value={option.value}>
                              {option.label}
                            </option>
                          ))}
                        </select>
                        <div className="pw-ref-buttons">
                          <button
                            type="button"
                            className="pw-icon-btn"
                            aria-label={`Move ${tag} up`}
                            title="Move up"
                            onClick={() => moveReference(ref.id, -1)}
                            disabled={loading || index === 0}
                          >
                            <ArrowUp size={14} aria-hidden="true" />
                          </button>
                          <button
                            type="button"
                            className="pw-icon-btn"
                            aria-label={`Move ${tag} down`}
                            title="Move down"
                            onClick={() => moveReference(ref.id, 1)}
                            disabled={loading || index === refs.length - 1}
                          >
                            <ArrowDown size={14} aria-hidden="true" />
                          </button>
                          <button
                            type="button"
                            className="pw-icon-btn"
                            aria-label={`Remove ${tag}`}
                            title="Remove"
                            onClick={() => removeReference(ref.id)}
                            disabled={loading}
                          >
                            <Trash2 size={14} aria-hidden="true" />
                          </button>
                        </div>
                      </div>
                      {ref.kind === 'audio' && (
                        <p className="pw-ref-note">context only — not analysed</p>
                      )}
                      {unused && <p className="pw-ref-note">not used in this mode</p>}
                    </div>
                  </li>
                )
              })}
            </ul>
          )}

          {media.limitProblem && (
            <p className="pw-inline-error" role="alert">
              {media.limitProblem}
            </p>
          )}
          <p className="pw-hint">
            Images and videos are analysed for this request. Audio remains declared context
            only — not analysed. Reference tags follow the current order.
          </p>
        </div>
      )}

      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title">Model &amp; refinement</div>
        </div>
        {config.models.length > 0 && (
          <div className="pw-field">
            <label htmlFor="pw-model" className="pw-label">
              Model
            </label>
            <select
              id="pw-model"
              className="form-select"
              value={model}
              onChange={(event) => setModel(event.target.value)}
              disabled={loading}
            >
              {config.models.map((entry) => (
                <option key={entry.id} value={entry.id}>
                  {entry.label || entry.id}
                </option>
              ))}
            </select>
          </div>
        )}
        <div className="pw-field">
          <label htmlFor="pw-refine" className="pw-label">
            Refine instruction (optional)
          </label>
          <textarea
            id="pw-refine"
            className="form-textarea pw-refine"
            rows={2}
            placeholder="e.g. Make the ending a slow close-up and keep the soundscape…"
            value={refineInstruction}
            onChange={(event) => setRefineInstruction(event.target.value)}
            disabled={loading}
          />
          <p className="pw-hint">
            Used by Refine on a generated prompt. Your edited prompt is sent as the base
            prompt.
          </p>
        </div>
      </div>

      <div className="pw-generate-block">
        <button
          type="button"
          className="pw-generate-btn"
          onClick={() => handleGenerate(false)}
          disabled={loading || !currentMode}
          aria-busy={loading}
        >
          {loading ? (
            <>
              <Loader2 size={18} className="pw-spin" aria-hidden="true" />
              Generating…
            </>
          ) : (
            <>
              <Wand2 size={18} aria-hidden="true" />
              Generate prompt
            </>
          )}
        </button>
        {loading && queuePosition !== null && (
          <p className="pw-queue" role="status">
            Queue position: {queuePosition}
          </p>
        )}
      </div>

      {error && (
        <div className="pw-error" role="alert">
          <AlertCircle size={16} aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {result && (
        <div className="grok-card pw-result-card">
          <div className="grok-card-header">
            <div className="grok-card-title">
              <CheckCircle2 size={16} aria-hidden="true" />
              Generated prompt
            </div>
            {(result.mode || result.model || currentMode) && (
              <span className="pw-result-meta">
                {[result.mode, result.model].filter(Boolean).join(' · ') || currentMode.label}
              </span>
            )}
          </div>

          <textarea
            className="form-textarea pw-result-text"
            aria-label="Generated prompt"
            value={promptText}
            onChange={(event) => setPromptText(event.target.value)}
            rows={8}
            disabled={loading}
          />

          <div className="pw-result-actions">
            <button
              type="button"
              className="pw-action-btn"
              onClick={handleCopy}
              disabled={!promptText.trim()}
            >
              {copied ? (
                <Check size={14} aria-hidden="true" />
              ) : (
                <Copy size={14} aria-hidden="true" />
              )}
              {copied ? 'Copied' : 'Copy prompt'}
            </button>
            <button
              type="button"
              className="pw-action-btn"
              onClick={() => handleGenerate(true)}
              disabled={loading || !refineInstruction.trim()}
              title={
                refineInstruction.trim()
                  ? 'Refine the edited prompt with the instruction above'
                  : 'Enter a refine instruction above first'
              }
            >
              <Wand2 size={14} aria-hidden="true" />
              Refine
            </button>
            {onSendToTool && sendTargets.length > 0 && (
              <div className="pw-send">
                <button
                  type="button"
                  className="pw-action-btn pw-send-toggle"
                  onClick={() => setSendMenuOpen((open) => !open)}
                  disabled={loading || !promptText.trim()}
                  aria-expanded={sendMenuOpen}
                >
                  <Send size={14} aria-hidden="true" />
                  Send to…
                  <ChevronDown size={12} aria-hidden="true" />
                </button>
                {sendMenuOpen && (
                  <div className="pw-send-menu" role="menu">
                    {sendTargets.map((target) => (
                      <button
                        key={target.id}
                        type="button"
                        role="menuitem"
                        className="pw-send-item"
                        onClick={() => handleSend(target.id)}
                      >
                        {target.label}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {negativeText && (
            <div className="pw-negative">
              <label htmlFor="pw-negative" className="pw-label">
                Negative prompt
              </label>
              <textarea
                id="pw-negative"
                className="form-textarea"
                value={negativeText}
                onChange={(event) => setNegativeText(event.target.value)}
                rows={2}
                disabled={loading}
              />
            </div>
          )}
        </div>
      )}

      <style>{PW_STYLES}</style>
    </div>
  )
}

const PW_STYLES = `
  .pw-tool {
    min-width: 0;
    max-width: 100%;
  }
  .pw-intro {
    margin-bottom: 12px;
  }
  .pw-intro-title {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 0.9rem;
    font-weight: 600;
    color: var(--text-primary, #eee);
  }
  .pw-intro p {
    margin: 6px 0 0;
    font-size: 0.76rem;
    line-height: 1.45;
    color: var(--text-muted, #888);
  }
  .pw-state {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    font-size: 0.82rem;
  }
  .pw-state-body {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 8px;
    min-width: 0;
  }
  .pw-state-body p {
    margin: 0;
    line-height: 1.45;
    overflow-wrap: anywhere;
  }
  .pw-mode-group {
    margin-bottom: 10px;
  }
  .pw-mode-group:last-child {
    margin-bottom: 0;
  }
  .pw-mode-group-title {
    margin-bottom: 6px;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--text-muted, #888);
  }
  .pw-mode-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .pw-mode-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    max-width: 100%;
    min-height: 32px;
    padding: 6px 10px;
    border: 1px solid var(--border-color, #444);
    border-radius: 8px;
    background: transparent;
    color: var(--text-primary, #eee);
    font-size: 0.77rem;
    font-family: inherit;
    line-height: 1.25;
    text-align: left;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  .pw-mode-btn span {
    overflow-wrap: anywhere;
  }
  .pw-mode-btn:hover:not(:disabled) {
    border-color: var(--accent-color, #7c3aed);
    background: rgba(124, 58, 237, 0.1);
  }
  .pw-mode-btn.active {
    background: var(--accent-color, #7c3aed);
    border-color: var(--accent-color, #7c3aed);
    color: #fff;
  }
  .pw-mode-btn:disabled {
    opacity: 0.55;
    cursor: not-allowed;
  }
  .pw-hint {
    margin: 6px 0 0;
    font-size: 0.71rem;
    line-height: 1.45;
    color: var(--text-muted, #888);
  }
  .pw-required {
    color: #fbbf24;
  }
  .pw-brief {
    min-height: 84px;
    max-height: 260px;
    overflow-y: auto;
    resize: none;
  }
  .pw-refine {
    min-height: 56px;
  }
  .pw-field {
    margin-bottom: 10px;
  }
  .pw-field:last-child {
    margin-bottom: 0;
  }
  .pw-field-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 5px;
  }
  .pw-field-head label,
  .pw-label {
    display: block;
    margin-bottom: 4px;
    font-size: 0.77rem;
    font-weight: 500;
    color: var(--text-secondary, #bbb);
  }
  .pw-field-head label {
    margin-bottom: 0;
  }
  .pw-field-value {
    font-size: 0.77rem;
    font-weight: 600;
    color: var(--text-primary, #eee);
  }
  .pw-range-ends {
    display: flex;
    justify-content: space-between;
    margin-top: 2px;
    font-size: 0.66rem;
    color: var(--text-muted, #888);
  }
  .pw-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .pw-chip {
    min-height: 30px;
    padding: 5px 10px;
    border: 1px solid var(--border-color, #444);
    border-radius: 8px;
    background: transparent;
    color: var(--text-primary, #eee);
    font-size: 0.77rem;
    font-family: inherit;
    cursor: pointer;
  }
  .pw-chip:hover:not(:disabled) {
    border-color: var(--accent-color, #7c3aed);
  }
  .pw-chip.active {
    background: var(--accent-color, #7c3aed);
    border-color: var(--accent-color, #7c3aed);
    color: #fff;
  }
  .pw-chip:disabled {
    opacity: 0.55;
    cursor: not-allowed;
  }
  .pw-counts {
    font-size: 0.68rem;
    line-height: 1.35;
    color: var(--text-muted, #888);
  }
  .pw-add-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }
  .pw-add-btn {
    position: relative;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 10px;
    border: 1px dashed var(--border-color, #444);
    border-radius: 8px;
    font-size: 0.77rem;
    color: var(--text-primary, #eee);
    cursor: pointer;
  }
  .pw-add-btn:hover {
    border-color: var(--accent-color, #7c3aed);
  }
  .pw-add-btn.disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .pw-file-input {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
  }
  .pw-ref-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin: 0;
    padding: 0;
    list-style: none;
  }
  .pw-ref-row {
    display: flex;
    gap: 10px;
    min-width: 0;
    padding: 8px;
    border: 1px solid var(--border-color, #333);
    border-radius: 10px;
    background: var(--bg-secondary, #1a1a1a);
  }
  .pw-ref-row.unused {
    opacity: 0.72;
  }
  .pw-ref-preview {
    display: flex;
    flex: 0 0 44px;
    align-items: center;
    justify-content: center;
    width: 44px;
    height: 44px;
    overflow: hidden;
    border-radius: 6px;
    background: #000;
    color: var(--text-muted, #888);
  }
  .pw-ref-preview img {
    display: block;
    width: 100%;
    height: 100%;
    object-fit: cover;
  }
  .pw-ref-body {
    display: flex;
    flex: 1;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
  }
  .pw-ref-top {
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
  }
  .pw-ref-tag {
    flex-shrink: 0;
    font-size: 0.72rem;
    font-weight: 600;
    white-space: nowrap;
    color: var(--accent-2, #60a5fa);
  }
  .pw-ref-name {
    flex: 1;
    min-width: 0;
    padding: 4px 6px;
    font-size: 0.73rem;
  }
  .pw-ref-uploading {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.71rem;
    color: var(--text-muted, #888);
  }
  .pw-ref-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  .pw-ref-role {
    flex: 1;
    min-width: 92px;
    padding: 4px 6px;
    font-size: 0.73rem;
  }
  .pw-ref-buttons {
    display: inline-flex;
    gap: 3px;
  }
  .pw-icon-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    padding: 0;
    border: 1px solid var(--border-color, #444);
    border-radius: 6px;
    background: transparent;
    color: var(--text-secondary, #bbb);
    cursor: pointer;
  }
  .pw-icon-btn:hover:not(:disabled) {
    border-color: var(--accent-color, #7c3aed);
    color: var(--text-primary, #fff);
  }
  .pw-icon-btn:disabled {
    opacity: 0.4;
    cursor: not-allowed;
  }
  .pw-ref-note {
    margin: 0;
    font-size: 0.67rem;
    color: var(--text-muted, #888);
  }
  .pw-inline-error {
    margin: 8px 0 0;
    padding: 8px 10px;
    border: 1px solid rgba(239, 68, 68, 0.3);
    border-radius: 8px;
    background: rgba(239, 68, 68, 0.1);
    color: #f87171;
    font-size: 0.75rem;
    line-height: 1.4;
  }
  .pw-generate-block {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-top: 2px;
  }
  .pw-generate-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    width: 100%;
    min-height: 44px;
    padding: 10px 14px;
    border: none;
    border-radius: 10px;
    background: var(--accent-color, #7c3aed);
    color: #fff;
    font-family: inherit;
    font-size: 0.88rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.15s ease;
  }
  .pw-generate-btn:hover:not(:disabled) {
    opacity: 0.92;
  }
  .pw-generate-btn:disabled {
    opacity: 0.55;
    cursor: not-allowed;
  }
  .pw-queue {
    margin: 0;
    font-size: 0.72rem;
    text-align: center;
    color: var(--text-muted, #888);
  }
  .pw-error {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    margin-top: 12px;
    padding: 10px 12px;
    border: 1px solid rgba(239, 68, 68, 0.35);
    border-radius: 8px;
    background: rgba(239, 68, 68, 0.1);
    color: #f87171;
    font-size: 0.78rem;
    line-height: 1.4;
    overflow-wrap: anywhere;
  }
  .pw-error svg {
    flex-shrink: 0;
    margin-top: 1px;
  }
  .pw-result-card {
    margin-top: 14px;
  }
  .pw-result-card .grok-card-title {
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .pw-result-meta {
    font-size: 0.68rem;
    color: var(--text-muted, #888);
    overflow-wrap: anywhere;
  }
  .pw-result-text {
    width: 100%;
    min-height: 170px;
    line-height: 1.5;
  }
  .pw-result-actions {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
  }
  .pw-action-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    min-height: 34px;
    padding: 7px 11px;
    border: 1px solid var(--border-color, #444);
    border-radius: 8px;
    background: transparent;
    color: var(--text-primary, #eee);
    font-family: inherit;
    font-size: 0.78rem;
    cursor: pointer;
    transition: border-color 0.15s ease, background 0.15s ease;
  }
  .pw-action-btn:hover:not(:disabled) {
    border-color: var(--accent-color, #7c3aed);
    background: rgba(124, 58, 237, 0.1);
  }
  .pw-action-btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .pw-send {
    position: relative;
  }
  .pw-send-menu {
    position: absolute;
    top: calc(100% + 6px);
    left: 0;
    z-index: 20;
    display: flex;
    flex-direction: column;
    min-width: 170px;
    padding: 4px;
    border: 1px solid var(--border-color, #444);
    border-radius: 10px;
    background: var(--bg-card, #1e1e1e);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
  }
  .pw-send-item {
    padding: 8px 10px;
    border: none;
    border-radius: 7px;
    background: transparent;
    color: var(--text-primary, #eee);
    font-family: inherit;
    font-size: 0.78rem;
    text-align: left;
    cursor: pointer;
  }
  .pw-send-item:hover {
    background: rgba(124, 58, 237, 0.15);
  }
  .pw-negative {
    margin-top: 10px;
  }
  .pw-spin {
    animation: pw-spin 1s linear infinite;
  }
  @keyframes pw-spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
  }
  @media (max-width: 520px) {
    .pw-ref-row {
      gap: 8px;
    }
    .pw-ref-preview {
      flex-basis: 36px;
      width: 36px;
      height: 36px;
    }
    .pw-result-actions {
      flex-direction: column;
      align-items: stretch;
    }
    .pw-send-menu {
      right: 0;
      left: 0;
      min-width: 0;
    }
  }
`
