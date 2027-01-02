import { useState, useEffect, useMemo, useCallback } from 'react'
import { ChevronDown, Wand2, Loader2, Sparkles } from 'lucide-react'
import InfoTooltip from '../../components/InfoTooltip'
import { DEBUG, getMediaUrl } from '../../config'
import { apiFetch } from '../../api'
import { useNSFW } from '../../contexts/NSFWContext'
import { useAuth } from '../../contexts/AuthContext'
import CameraPositionSelector, { getCameraPositionPrefix } from '../../components/CameraPositionSelector'
import MediaImportModal from '../../components/MediaImportModal'
import useLLMEnhance from '../../hooks/useLLMEnhance'
import useGeneration from '../../hooks/useGeneration'
import LLMQueueIndicator from '../../components/LLMQueueIndicator'
import { PROMPT_LLM_MODELS, DEFAULT_PROMPT_LLM } from '../../constants/llmModels'
import { useToolSettings } from '../../hooks/useToolSettings'
import ResetDefaultsButton from '../../components/ResetDefaultsButton'

// Models grouped by category. Each entry carries the specs shown in the
// dropdown/detail panel and the recommended defaults applied when the model
// is selected:
//   steps + cfg (SDXL/Krea 2) or guidance (Flux-family) + sampler/scheduler —
//   applied to the matching state so a switch from SDXL (30 steps, CFG 7.5,
//   karras) never leaks into Krea 2/Flux. `usesGuidance` marks Flux-family
//   models: their adapters read the request's `cfg` field as guidance, so the
//   UI sends the `guidance` slider state there.
const MODEL_GROUPS = {
  krea2: {
    label: '⚡ Krea 2',
    desc: 'Fast, expressive',
    models: [
      {
        value: 'krea2_turbo_int8_convrot.safetensors',
        label: 'Krea 2 Turbo (INT8 ConvRot)',
        desc: 'Distilled Krea 2 — fast, high quality',
        family: 'Krea 2',
        format: 'INT8 ConvRot · 13.49 GB',
        steps: 8, cfg: 1.0, sampler: 'euler', scheduler: 'simple',
      },
      {
        value: 'Muse by Stable Yogi Krea2 V4.5 Civ INT8-ConvRot C98.safetensors',
        label: 'Muse by Stable Yogi Krea 2 V4.5 (INT8 ConvRot)',
        desc: 'Muse V4.5 finetune — cinematic, detailed. Published as Euler · Beta · 10 steps · CFG 1',
        family: 'Krea 2',
        format: 'INT8 ConvRot · 13.49 GB',
        steps: 10, cfg: 1.0, sampler: 'euler', scheduler: 'beta',
      },
    ]
  },
  flux: {
    label: '⚡ Flux',
    desc: 'Best quality',
    models: [
      {
        value: 'flux1-dev-fp8',
        label: 'Flux.1 Dev (FP8)',
        desc: 'Highest quality, slower — guidance-based',
        family: 'Flux',
        format: 'FP8 · 17 GB',
        steps: 20, guidance: 3.5, sampler: 'euler', scheduler: 'simple',
        usesGuidance: true,
      },
    ]
  },
  flux2: {
    label: '🌌 Flux 2',
    desc: 'Newest, multi-GPU',
    models: [
      {
        value: 'flux2-dev-Q4_K_M.gguf',
        label: 'Flux.2 Dev (GGUF Q4)',
        desc: '32B, multi-GPU — guidance-based',
        family: 'Flux 2',
        format: 'GGUF Q4_K_M · 32B',
        steps: 20, guidance: 4.0, sampler: 'euler', scheduler: 'simple',
        usesGuidance: true,
      },
    ]
  },
  sdxl: {
    label: '🎨 SDXL-Pony',
    desc: 'NSFW ecosystem',
    models: [
      {
        value: 'CyberRealistic_Pony_v14.1_FP16.safetensors',
        label: 'CyberRealistic Pony',
        desc: 'Photorealistic + Pony tags',
        family: 'SDXL-Pony',
        format: 'FP16',
        steps: 30, cfg: 7.5, sampler: 'dpmpp_2m', scheduler: 'karras',
      },
      {
        value: 'ponyDiffusionV6XL_v6StartWithThisOne.safetensors',
        label: 'Pony Diffusion V6',
        desc: 'Booru tags, NSFW',
        family: 'SDXL-Pony',
        format: 'FP16',
        steps: 30, cfg: 7.5, sampler: 'dpmpp_2m', scheduler: 'karras',
      },
      {
        value: 'reapony_v90.safetensors',
        label: 'Reapony V9',
        desc: 'Realistic + Pony',
        family: 'SDXL-Pony',
        format: 'FP16',
        steps: 30, cfg: 7.5, sampler: 'dpmpp_2m', scheduler: 'karras',
      },
    ]
  },
}

// Determine model type
const getModelType = (modelValue) => {
  for (const [type, group] of Object.entries(MODEL_GROUPS)) {
    if (group.models.find(m => m.value === modelValue)) return type
  }
  return 'sdxl'
}

// Spec entry (label, quant, recommended defaults) for the selected model.
const getModelSpec = (modelValue) => {
  for (const group of Object.values(MODEL_GROUPS)) {
    const found = group.models.find(m => m.value === modelValue)
    if (found) return found
  }
  return null
}

// One-line spec summary shown in the dropdown option and detail panel.
const formatModelSpecs = (m) => {
  const cfgLabel = m.usesGuidance ? `Guidance ${m.guidance}` : `CFG ${m.cfg}`
  return `${m.format} · ${m.steps} steps · ${cfgLabel} · ${m.sampler}/${m.scheduler}`
}

// Sampler/scheduler controls offered for SDXL. Krea 2 and Flux families expose
// no sampler/scheduler choice, so their (persisted) pair must be the model's
// recommended pair.
const SDXL_SAMPLERS = ['euler', 'euler_ancestral', 'dpmpp_2m', 'dpmpp_sde']
const SDXL_SCHEDULERS = ['normal', 'karras', 'exponential', 'sgm_uniform']

// Max LoRA slots per model type (mirrors backend adapter max_loras)
const MAX_LORAS = { sdxl: 3, krea2: 1 }
const getMaxLoras = (modelValue) => MAX_LORAS[getModelType(modelValue)] || 0

// LoRA base-model families each T2I model type accepts (mirrors the backend
// router's filter_loras compat check). Unknown base_model ('') stays available
// to SDXL for backward compatibility with older catalog entries.
const LORA_FAMILIES = {
  krea2: ['krea2'],
  sdxl: ['sdxl', 'pony', 'illustrious', 'noob', 'nai', ''],
}

const T2I_DEFAULTS = {
  prompt: '', negativePrompt: 'ugly, deformed, blurry, low quality, bad anatomy, watermark, signature, text',
  aspectRatio: '1:1', model: 'CyberRealistic_Pony_v14.1_FP16.safetensors', batchCount: 1,
  enhanceModel: DEFAULT_PROMPT_LLM, cameraPosition: '',
  selectedLoras: [{ name: 'None', strength: 1.0 }, { name: 'None', strength: 1.0 }, { name: 'None', strength: 1.0 }],
  steps: 30, cfg: 7.5, guidance: 3.5, seed: -1, sampler: 'dpmpp_2m', scheduler: 'karras',
}

export default function TextToImageTool({ onOutput, onJobSubmitted, pendingImport = null, onImportConsumed = null }) {
  const { nsfwEnabled } = useNSFW()
  const { user, requestLogin } = useAuth()
  const { initial, save: saveSettings, resetDefaults } = useToolSettings('text_to_image', T2I_DEFAULTS)

  const [prompt, setPrompt] = useState(initial.prompt)
  const [negativePrompt, setNegativePrompt] = useState(initial.negativePrompt)
  const [aspectRatio, setAspectRatio] = useState(initial.aspectRatio)
  const [model, setModel] = useState(initial.model)
  const [batchCount, setBatchCount] = useState(initial.batchCount)
  const [isGenerating, setIsGenerating] = useState(false)
  const [isEnhancing, setIsEnhancing] = useState(false)
  const [enhanceModel, setEnhanceModel] = useState(initial.enhanceModel)
  const [error, setError] = useState('')
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [lastQueued, setLastQueued] = useState(null)
  const [cameraPosition, setCameraPosition] = useState(initial.cameraPosition)

  // LoRA settings
  const [availableLoras, setAvailableLoras] = useState([])
  const [selectedLoras, setSelectedLoras] = useState(initial.selectedLoras)

  // Advanced settings
  const [steps, setSteps] = useState(initial.steps)
  const [cfg, setCfg] = useState(initial.cfg)
  const [guidance, setGuidance] = useState(initial.guidance)  // For Flux
  const [seed, setSeed] = useState(initial.seed)
  const [sampler, setSampler] = useState(initial.sampler)
  const [scheduler, setScheduler] = useState(initial.scheduler)

  const selectedModelSpec = getModelSpec(model)

  // Apply a model spec's recommended defaults to the generation state
  // (steps, cfg/guidance, sampler, scheduler) so switching families never
  // leaves SDXL's 30 steps / CFG 7.5 on a Krea 2 or Flux model.
  const applyModelDefaults = (spec) => {
    if (!spec) return
    setSteps(spec.steps)
    setCfg(spec.usesGuidance ? spec.guidance : spec.cfg)
    if (spec.usesGuidance) setGuidance(spec.guidance)
    setSampler(spec.sampler)
    setScheduler(spec.scheduler)
  }

  const handleModelChange = (nextModel) => {
    setModel(nextModel)
    applyModelDefaults(getModelSpec(nextModel))
  }

  // One-time hydration guard for settings persisted by the old button-grid UI:
  // selecting Krea 2/Flux there did not reset sampler/scheduler, so a saved
  // model can carry SDXL's dpmpp_2m/karras pair (and 30 steps / CFG 7.5) into
  // the first Generate. Krea 2 and Flux expose no sampler/scheduler controls,
  // so when the hydrated pair differs from the selected model's pinned pair,
  // re-apply that model's recommended defaults once. SDXL is intentionally
  // left untouched: imported workflows can persist any sampler/scheduler value
  // (e.g. dpmpp_2m_sde / ddim_uniform) and must not be reset on load, and valid
  // persisted Krea 2/Flux custom steps/cfg still survive.
  useEffect(() => {
    const spec = getModelSpec(model)
    if (!spec) return
    if (getModelType(model) === 'sdxl') return
    if (sampler === spec.sampler && scheduler === spec.scheduler) return
    applyModelDefaults(spec)
  }, []) // eslint-disable-line react-hooks/exhaustive-deps -- mount-only hydration guard

  // ── Auto-save settings ──────────────────────────────────────────────
  const settingsSnapshot = useMemo(() => ({
    prompt, negativePrompt, aspectRatio, model, batchCount, enhanceModel,
    cameraPosition, selectedLoras, steps, cfg, guidance, seed, sampler, scheduler,
  }), [prompt, negativePrompt, aspectRatio, model, batchCount, enhanceModel,
    cameraPosition, selectedLoras, steps, cfg, guidance, seed, sampler, scheduler])
  useEffect(() => { saveSettings(settingsSnapshot) }, [settingsSnapshot, saveSettings])

  const handleResetDefaults = useCallback(() => {
    const d = resetDefaults()
    setPrompt(d.prompt); setNegativePrompt(d.negativePrompt); setAspectRatio(d.aspectRatio)
    setModel(d.model); setBatchCount(d.batchCount); setEnhanceModel(d.enhanceModel)
    setCameraPosition(d.cameraPosition); setSelectedLoras(d.selectedLoras)
    setSteps(d.steps); setCfg(d.cfg); setGuidance(d.guidance); setSeed(d.seed)
    setSampler(d.sampler); setScheduler(d.scheduler)
  }, [resetDefaults])

  // Pending import modal state
  const [importModal, setImportModal] = useState(null)  // { item, workflow }

  // When Dashboard sends a new pendingImport, show the modal
  useEffect(() => {
    if (!pendingImport) return
    setImportModal(pendingImport)
    if (onImportConsumed) onImportConsumed()
  }, [pendingImport])

  const handleApplyImport = (selected) => {
    if (selected.positive)  setPrompt(selected.positive)
    if (selected.negative)  setNegativePrompt(selected.negative)
    if (selected.steps)     setSteps(selected.steps)
    if (selected.cfg)       setCfg(selected.cfg)
    if (selected.sampler)   setSampler(selected.sampler)
    if (selected.scheduler) setScheduler(selected.scheduler)
    if (selected.seed)      setSeed(selected.seed)
    setImportModal(null)
  }

  // Random subjects for empty prompt generation
  const randomSubjects = [
    'beautiful woman in elegant dress',
    'handsome man in suit',
    'cute cat lounging',
    'majestic wolf in forest',
    'futuristic city skyline',
    'fantasy castle on mountain',
    'cozy coffee shop interior',
    'tropical beach sunset',
    'mystical forest with glowing mushrooms',
    'cyberpunk street at night',
    'portrait of elegant lady',
    'vintage car in countryside',
    'underwater coral reef',
    'astronaut on alien planet',
    'steampunk airship',
  ]

  // LLM prompt enhancement queue
  const llm = useLLMEnhance()

  // Enhance prompt with LLM (via async queue)
  const handleEnhancePrompt = async () => {
    if (isEnhancing) return
    setIsEnhancing(true)
    setError('')

    // If empty, pick a random subject
    const inputPrompt = prompt.trim() || randomSubjects[Math.floor(Math.random() * randomSubjects.length)]

    const result = await llm.enhance({
      input: inputPrompt,
      mode: 'expand',
      include_negative: true,
      include_motion: false,
      model: enhanceModel,
    })

    if (result) {
      setPrompt(result.prompt)
      if (result.negative_prompt) setNegativePrompt(result.negative_prompt)
    } else if (llm.error) {
      setError(`Enhance failed: ${llm.error}`)
    }
    setIsEnhancing(false)
  }

  // Fetch available LoRAs on mount
  useEffect(() => {
    const fetchLoras = async () => {
      try {
        const res = await apiFetch('/loras')
        if (res.ok) {
          const data = await res.json()
          setAvailableLoras(data.loras || [])
        }
      } catch (e) {
        console.warn('Failed to fetch LoRAs:', e)
      }
    }
    fetchLoras()
  }, [])

  // Filter LoRAs by NSFW setting and by base-model compatibility with the
  // selected model (krea2 models only see krea2 LoRAs, etc.)
  const filteredLoras = useMemo(() => {
    const family = LORA_FAMILIES[getModelType(model)] || []
    const nsfwFiltered = nsfwEnabled ? availableLoras : availableLoras.filter(l => !l.nsfw)
    return nsfwFiltered.filter(l => family.includes(l.base_model || ''))
  }, [availableLoras, nsfwEnabled, model])

  // Reset LoRA slots that are incompatible with the newly selected model,
  // otherwise a stale selection would be sent and silently dropped server-side
  useEffect(() => {
    if (!availableLoras.length) return
    const family = LORA_FAMILIES[getModelType(model)] || []
    setSelectedLoras(prev => {
      const next = prev.map(l => {
        if (l.name === 'None') return l
        const entry = availableLoras.find(a => a.name === l.name)
        return entry && family.includes(entry.base_model || '') ? l : { ...l, name: 'None' }
      })
      return next.some((l, i) => l.name !== prev[i].name) ? next : prev
    })
  }, [model, availableLoras])

  // Update LoRA selection
  const updateLora = (index, field, value) => {
    setSelectedLoras(prev => {
      const updated = [...prev]
      updated[index] = { ...updated[index], [field]: value }
      return updated
    })
  }

  const { generate } = useGeneration()

  const resolveImmediateImageOutput = useCallback((result) => {
    const resultUrl = result?.meta?.result_url
    const resultPath = result?.meta?.result_path

    let backendPath = resultUrl || null

    if (!backendPath && typeof resultPath === 'string') {
      if (resultPath.includes('/media/generated/')) {
        backendPath = `/media/generated/${resultPath.split('/media/generated/')[1]}`
      } else if (resultPath.includes('/ComfyUI/output/')) {
        backendPath = `/comfyui/output/${resultPath.split('/ComfyUI/output/')[1]}`
      }
    }

    if (!backendPath) return null

    const filename = result?.meta?.filename || backendPath.split('/').pop() || 'generated-image.png'
    const mediaUrl = getMediaUrl(backendPath)

    return {
      kind: 'image',
      url: mediaUrl,
      backendUrl: mediaUrl,
      filename,
    }
  }, [])

  const handleGenerate = async () => {
    // Check if user is logged in
    if (!user) {
      requestLogin('Log in om te genereren')
      return
    }

    if (!prompt.trim()) return
    setIsGenerating(true)
    setError('')
    setLastQueued(null)

    try {
      const queuedJobs = []

      // Build prompt with camera position prefix
      const positionPrefix = getCameraPositionPrefix(cameraPosition)
      const finalPrompt = positionPrefix + prompt

      // Coherent per-model payload: Flux-family adapters read `cfg` as
      // guidance, so the guidance slider value is what gets sent for them.
      // Krea 2 has no sampler/scheduler controls in the UI — the selected
      // checkpoint's registry pair is sent (Turbo euler/simple, Muse euler/beta).
      const modelType = getModelType(model)
      const payloadCfg = selectedModelSpec?.usesGuidance
        ? parseFloat(guidance)
        : parseFloat(cfg)
      const payloadSampler = modelType === 'krea2' && selectedModelSpec
        ? selectedModelSpec.sampler
        : sampler
      const payloadScheduler = modelType === 'krea2' && selectedModelSpec
        ? selectedModelSpec.scheduler
        : scheduler
      let adapterHint = 'sdxl-local-t2i'
      if (modelType === 'flux') adapterHint = 'flux-local-t2i'
      else if (modelType === 'krea2') adapterHint = 'krea2-local-t2i'
      else if (modelType === 'flux2') adapterHint = 'flux2-local-t2i'

      for (let i = 0; i < batchCount; i++) {
        if (DEBUG) console.debug('🎨 T2I V2 request:', { adapterHint, modelType, model })

        const requestPayload = {
          operation: 'generate',
          target_type: 'image',
          adapter_hint: adapterHint,
          prompt: finalPrompt,
          negative_prompt: negativePrompt || undefined,
          seed: parseInt(seed, 10),
          steps: parseInt(steps, 10),
          cfg: payloadCfg,
          aspect_ratio: aspectRatio,
          checkpoint: model, // Some adapters use this, some ignore it securely
          sampler: payloadSampler,
          scheduler: payloadScheduler,
          loras: selectedLoras.filter(l => l.name && l.name !== 'None').map(l => ({ name: l.name, strength: l.strength }))
        }

        const result = await generate(requestPayload)

        if (!result) {
          // generate() returned null, meaning error occurred (handled inside hook or aborted).
          // We can break early to not keep failing the batch
          break
        }

        if (DEBUG) console.log(`📋 Batch ${i+1}/${batchCount} queued:`, result)

        const immediateOutput = resolveImmediateImageOutput(result)
        if (immediateOutput) {
          if (onOutput) onOutput(immediateOutput)
          continue
        }

        // Track queued job
        if (result.prompt_id) {
          queuedJobs.push(result.prompt_id)
        }

        // Notify queue indicator
        if (onJobSubmitted) onJobSubmitted({ prompt_id: result.prompt_id })
      }

      if (queuedJobs.length > 0) {
        // Show queued confirmation
        setLastQueued({
          count: queuedJobs.length,
          model: getModelLabel(),
          promptIds: queuedJobs
        })
      }

    } catch (e) {
      console.error('Generation error:', e)
      setError(e.message || 'Failed to generate image')
    } finally {
      setIsGenerating(false)
    }
  }

  // Get model display label
  const getModelLabel = () => {
    for (const group of Object.values(MODEL_GROUPS)) {
      const found = group.models.find(m => m.value === model)
      if (found) return found.label
    }
    return model
  }

  return (
    <div className="tool-container">
      {/* Import from previous generation modal */}
      {importModal && (
        <MediaImportModal
          item={importModal.item}
          parsedData={importModal.workflow}
          availableFields={['positive', 'negative', 'steps', 'cfg', 'sampler', 'scheduler', 'seed']}
          onApply={handleApplyImport}
          onClose={() => setImportModal(null)}
        />
      )}

      {/* Model Selection - Detailed dropdown with per-model specs */}
      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            Model
            <ResetDefaultsButton onReset={handleResetDefaults} />
          </div>
          <span className="nav-badge" style={{ fontSize: '0.7rem' }}>
            {getModelType(model).toUpperCase()}
          </span>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
          <div style={{ position: 'relative' }}>
            <select
              aria-label="Model"
              value={model}
              onChange={(e) => handleModelChange(e.target.value)}
              style={{
                width: '100%',
                padding: '10px 36px 10px 12px',
                backgroundColor: 'var(--bg-secondary, #1a1a1a)',
                border: '1px solid var(--border-color)',
                borderRadius: '8px',
                color: 'var(--text-primary, #fff)',
                fontSize: '0.9rem',
                appearance: 'none',
                cursor: 'pointer',
              }}
            >
              {Object.entries(MODEL_GROUPS).map(([groupKey, group]) => (
                <optgroup key={groupKey} label={group.label}>
                  {group.models.map((m) => (
                    <option key={m.value} value={m.value}>
                      {m.label} — {formatModelSpecs(m)}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
            <ChevronDown
              size={18}
              style={{
                position: 'absolute',
                right: '12px',
                top: '50%',
                transform: 'translateY(-50%)',
                pointerEvents: 'none',
                color: 'var(--text-muted)',
              }}
            />
          </div>

          {/* Selected-model detail panel: family, quant, recommended settings */}
          {selectedModelSpec && (
            <div
              data-testid="model-detail-panel"
              style={{
                padding: '10px 12px',
                backgroundColor: 'var(--bg-input)',
                border: '1px solid var(--border-color)',
                borderRadius: '8px',
                fontSize: '0.78rem',
                color: 'var(--text-secondary)',
                display: 'flex',
                flexDirection: 'column',
                gap: '4px',
              }}
            >
              <div>
                <strong style={{ color: 'var(--text-primary, #fff)' }}>{selectedModelSpec.family}</strong>
                {' · '}
                {selectedModelSpec.format}
              </div>
              <div>
                Recommended: {selectedModelSpec.steps} steps ·{' '}
                {selectedModelSpec.usesGuidance
                  ? `Guidance ${selectedModelSpec.guidance}`
                  : `CFG ${selectedModelSpec.cfg}`}
              </div>
              <div>
                Sampler / scheduler: {selectedModelSpec.sampler} / {selectedModelSpec.scheduler}
              </div>
              <div style={{ color: 'var(--text-muted)' }}>{selectedModelSpec.desc}</div>
            </div>
          )}
        </div>
      </div>

      {/* Prompt Input */}
      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title">Positive Prompt</div>
          <div style={{ display: 'flex', gap: '4px', alignItems: 'center' }}>
            <select
              value={enhanceModel}
              onChange={(e) => setEnhanceModel(e.target.value)}
              style={{ fontSize: '10px', height: '24px', padding: '0 4px',
                background: 'var(--bg-secondary, #1a1a1a)',
                border: '1px solid var(--border-color, #444)',
                borderRadius: '4px', color: 'var(--text-muted, #aaa)',
                cursor: 'pointer', maxWidth: '120px' }}
              title="LLM model for prompt enhancement"
            >
              {PROMPT_LLM_MODELS.map((m) => (
                <option key={m.id} value={m.id}>{m.label}</option>
              ))}
            </select>
            <button
              className="icon-btn"
              style={{ width: '24px', height: '24px', padding: '4px' }}
              onClick={handleEnhancePrompt}
              disabled={isEnhancing}
              title={prompt.trim() ? 'Enhance prompt with AI' : 'Generate random prompt with AI'}
            >
              {isEnhancing ? <Loader2 size={12} className="spin" /> : <Wand2 size={12} />}
            </button>
            <LLMQueueIndicator queuePosition={llm.queuePosition} isLoading={llm.isLoading} />
          </div>
        </div>
        <textarea
          className="form-textarea"
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          rows={4}
          placeholder="A attractive blonde woman, tattoos, looking at me defiantly..."
          style={{
            backgroundColor: '#0f0f0f',
            border: 'none',
            resize: 'none',
          }}
        />
        {/* Camera Position Selector */}
        <CameraPositionSelector value={cameraPosition} onChange={setCameraPosition} style={{ marginTop: '12px' }} />
      </div>

      {/* Negative Prompt (for SDXL, not Flux) */}
      {getModelType(model) === 'sdxl' && (
        <div className="grok-card">
          <div className="grok-card-header">
            <div className="grok-card-title">Negative Prompt</div>
          </div>
          <textarea
            className="form-textarea"
            value={negativePrompt}
            onChange={(e) => setNegativePrompt(e.target.value)}
            rows={2}
            placeholder="ugly, deformed, blurry..."
            style={{
              backgroundColor: '#0f0f0f',
              border: 'none',
              resize: 'none',
              fontSize: '0.85rem'
            }}
          />
        </div>
      )}

      {/* Aspect Ratio */}
      <div className="grok-card">
        <div className="grok-card-header">
          <div className="grok-card-title">Aspect Ratio</div>
        </div>
        <div className="aspect-grid" style={{ gridTemplateColumns: 'repeat(5, 1fr)' }}>
          {[
            { label: '1:1', icon: <div style={{ width: '18px', height: '18px', border: '1px solid currentColor' }} /> },
            { label: '16:9', icon: <div style={{ width: '24px', height: '14px', border: '1px solid currentColor' }} /> },
            { label: '9:16', icon: <div style={{ width: '14px', height: '24px', border: '1px solid currentColor' }} /> },
            { label: '4:3', icon: <div style={{ width: '20px', height: '15px', border: '1px solid currentColor' }} /> },
            { label: '3:4', icon: <div style={{ width: '15px', height: '20px', border: '1px solid currentColor' }} /> },
            { label: '2:3', icon: <div style={{ width: '16px', height: '24px', border: '1px solid currentColor' }} /> },
            { label: '3:2', icon: <div style={{ width: '24px', height: '16px', border: '1px solid currentColor' }} /> },
            { label: '4:5', icon: <div style={{ width: '16px', height: '20px', border: '1px solid currentColor' }} /> },
            { label: '5:4', icon: <div style={{ width: '20px', height: '16px', border: '1px solid currentColor' }} /> },
            { label: '9:21', icon: <div style={{ width: '10px', height: '24px', border: '1px solid currentColor' }} /> },
            { label: '21:9', icon: <div style={{ width: '24px', height: '10px', border: '1px solid currentColor' }} /> },
          ].map((ratio) => (
            <button
              key={ratio.label}
              className={`aspect-btn ${aspectRatio === ratio.label ? 'active' : ''}`}
              onClick={() => setAspectRatio(ratio.label)}
              style={{ height: '60px' }}
            >
              <div className="aspect-icon" style={{ background: 'transparent', display: 'flex', alignItems: 'center', justifyContent: 'center', border: 'none', marginBottom: '4px' }}>
                {ratio.icon}
              </div>
              <span className="aspect-label" style={{ fontSize: '0.65rem' }}>{ratio.label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Advanced Settings */}
      <div className="grok-card">
        <div
          className="grok-card-header"
          style={{ cursor: 'pointer' }}
          onClick={() => setShowAdvanced(!showAdvanced)}
        >
          <div className="grok-card-title">Advanced Settings</div>
          <ChevronDown
            size={16}
            className="text-muted"
            style={{
              transform: showAdvanced ? 'rotate(180deg)' : 'rotate(0deg)',
              transition: 'transform 0.2s'
            }}
          />
        </div>

        {showAdvanced && (
          <>
            {/* Batch Count */}
            <div className="form-group">
              <label className="grok-section-label">Batch Count <InfoTooltip text="Number of images to generate at once. Higher = more variations to choose from, but takes longer. Start with 1 for quick testing, use 2-4 when exploring prompt ideas." /></label>
              <div className="grok-toggle-group">
                {[1, 2, 3, 4].map((num) => (
                  <button
                    key={num}
                    className={`grok-toggle-btn ${batchCount === num ? 'active' : ''}`}
                    onClick={() => setBatchCount(num)}
                  >
                    {num}
                  </button>
                ))}
              </div>
            </div>

            {/* Flux-specific settings (Flux.1 + Flux.2 share the guidance-based model family) */}
            {(getModelType(model) === 'flux' || getModelType(model) === 'flux2') && (
              <>
                <div className="form-group" style={{ marginTop: '12px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                    <label className="grok-section-label">Steps <InfoTooltip text={`Number of denoising iterations. Flux needs 10-30 steps. ${selectedModelSpec?.label || 'Flux'} recommends ${selectedModelSpec?.steps ?? 20} steps.`} /></label>
                    <span className="nav-badge">{steps}</span>
                  </div>
                  <input
                    type="range"
                    min="10"
                    max="30"
                    value={steps}
                    onChange={(e) => setSteps(parseInt(e.target.value))}
                    className="form-range"
                  />
                </div>

                <div className="form-group">
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                    <label className="grok-section-label">Guidance <InfoTooltip text={`Controls how much the model follows your prompt vs being creative. Low (1-3) = more creative freedom. High (7-10) = strict prompt adherence. Default: ${selectedModelSpec?.usesGuidance ? selectedModelSpec.guidance : 3.5} for ${selectedModelSpec?.label || 'Flux'}.`} /></label>
                    <span className="nav-badge">{guidance}</span>
                  </div>
                  <input
                    type="range"
                    min="1"
                    max="10"
                    step="0.5"
                    value={guidance}
                    onChange={(e) => setGuidance(parseFloat(e.target.value))}
                    className="form-range"
                  />
                </div>

                <div className="form-group">
                  <label className="grok-section-label">Seed (-1 = random) <InfoTooltip text="Use -1 for a random seed. Set a specific number to reproduce the exact same image with identical settings." /></label>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(parseInt(e.target.value) || -1)}
                    className="form-input"
                    style={{
                      backgroundColor: '#0f0f0f',
                      border: '1px solid #333',
                      borderRadius: '6px',
                      padding: '8px',
                      width: '100%'
                    }}
                  />
                </div>
              </>
            )}

            {/* SDXL settings */}
            {getModelType(model) === 'sdxl' && (
              <>
                <div className="form-group" style={{ marginTop: '12px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                    <label className="grok-section-label">Steps <InfoTooltip text="Denoising steps. More = better quality. 20-30 is good for SDXL. 50 for absolute best quality (slow)." /></label>
                    <span className="nav-badge">{steps}</span>
                  </div>
                  <input
                    type="range"
                    min="10"
                    max="50"
                    value={steps}
                    onChange={(e) => setSteps(parseInt(e.target.value))}
                    className="form-range"
                  />
                </div>

                <div className="form-group">
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                    <label className="grok-section-label">CFG Scale <InfoTooltip text="Classifier-Free Guidance. Low (1-5) = creative, dreamy. Medium (7-10) = balanced. High (12-15) = strict prompt adherence but may over-saturate. Default: 7 for SDXL." /></label>
                    <span className="nav-badge">{cfg}</span>
                  </div>
                  <input
                    type="range"
                    min="1"
                    max="15"
                    step="0.5"
                    value={cfg}
                    onChange={(e) => setCfg(parseFloat(e.target.value))}
                    className="form-range"
                  />
                </div>

                <div className="form-group">
                  <label className="grok-section-label">Sampler <InfoTooltip text="The sampling algorithm used for denoising. euler = simple/fast. dpmpp_2m = high quality. euler_ancestral = more variation. dpmpp_sde = slower but very detailed." /></label>
                  <div className="grok-toggle-group" style={{ flexWrap: 'wrap', gap: '4px' }}>
                      {SDXL_SAMPLERS.map((s) => (
                      <button
                        key={s}
                        className={`grok-toggle-btn ${sampler === s ? 'active' : ''}`}
                        onClick={() => setSampler(s)}
                        style={{ fontSize: '0.7rem', padding: '4px 8px' }}
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="form-group">
                  <label className="grok-section-label">Scheduler <InfoTooltip text="Controls the noise schedule curve. normal = standard. karras = smooth transitions (recommended for most). exponential = more aggressive. sgm_uniform = even spacing." /></label>
                  <div className="grok-toggle-group" style={{ flexWrap: 'wrap', gap: '4px' }}>
                      {SDXL_SCHEDULERS.map((s) => (
                      <button
                        key={s}
                        className={`grok-toggle-btn ${scheduler === s ? 'active' : ''}`}
                        onClick={() => setScheduler(s)}
                        style={{ fontSize: '0.7rem', padding: '4px 8px' }}
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="form-group">
                  <label className="grok-section-label">Seed (-1 = random) <InfoTooltip text="Use -1 for random. Set a specific seed to reproduce the exact same image." /></label>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(parseInt(e.target.value) || -1)}
                    className="form-input"
                    style={{
                      backgroundColor: '#0f0f0f',
                      border: '1px solid #333',
                      borderRadius: '6px',
                      padding: '8px',
                      width: '100%'
                    }}
                  />
                </div>
              </>
            )}

            {/* LoRA Settings (SDXL: 3 slots, Krea 2: 1 slot) */}
            {getMaxLoras(model) > 0 && (
                  <div className="form-group">
                    <label className="grok-section-label" style={{ marginBottom: '8px' }}>
                      LoRAs (up to {getMaxLoras(model)}) <InfoTooltip text="LoRA (Low-Rank Adaptation) models add specific styles, characters, or concepts to your images. Adjust strength per LoRA — 0.5-1.0 is usually best." /> {!nsfwEnabled && availableLoras.some(l => l.nsfw) && (
                        <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginLeft: '8px' }}>
                          ({availableLoras.filter(l => l.nsfw).length} hidden by NSFW filter)
                        </span>
                      )}
                    </label>
                    {selectedLoras.slice(0, getMaxLoras(model)).map((lora, idx) => {
                      const isActive = lora.name !== 'None'
                      return (
                        <div key={idx} style={{
                          marginBottom: '10px',
                          padding: '10px',
                          backgroundColor: 'var(--bg-input)',
                          border: '1px solid #333',
                          borderRadius: '8px'
                        }}>
                          <div style={{
                            display: 'flex',
                            justifyContent: 'space-between',
                            alignItems: 'center',
                            marginBottom: '8px'
                          }}>
                            <span style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--text-muted)' }}>
                              LoRA #{idx + 1}
                            </span>
                            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', opacity: isActive ? 1 : 0.5 }}>
                              {isActive ? lora.strength.toFixed(2) : 'Inactive'}
                            </span>
                          </div>
                          <select
                            value={lora.name}
                            onChange={(e) => updateLora(idx, 'name', e.target.value)}
                            style={{
                              width: '100%',
                              backgroundColor: '#0f0f0f',
                              border: '1px solid #333',
                              borderRadius: '6px',
                              padding: '8px 10px',
                              color: '#fff',
                              fontSize: '0.75rem',
                              marginBottom: '10px'
                            }}
                          >
                            <option value="None">None</option>
                            {filteredLoras.map((l) => (
                              <option key={l.path} value={l.name}>{l.name}</option>
                            ))}
                          </select>
                          <div style={{ opacity: isActive ? 1 : 0.45 }}>
                            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                              <label style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Strength</label>
                              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{lora.strength.toFixed(2)}</span>
                            </div>
                            <input
                              type="range"
                              min="0"
                              max="2"
                              step="0.05"
                              value={lora.strength}
                              onChange={(e) => updateLora(idx, 'strength', parseFloat(e.target.value))}
                              disabled={!isActive}
                              style={{
                                width: '100%',
                                cursor: isActive ? 'pointer' : 'not-allowed',
                                accentColor: 'var(--primary-color)'
                              }}
                            />
                          </div>
                        </div>
                      )
                    })}
                    <div style={{ fontSize: '0.65rem', opacity: 0.5, marginTop: '4px' }}>
                      Strength: 0.5-1.0 recommended
                    </div>
                  </div>
                )}

            {/* Krea 2 settings (per-model: Turbo 8 steps / CFG 1 euler/simple, Muse V4.5 10 steps / CFG 1 euler/beta) */}
            {getModelType(model) === 'krea2' && (
              <>
                <div className="form-group" style={{ marginTop: '12px' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                    <label className="grok-section-label">Steps <InfoTooltip text={`${selectedModelSpec?.label || 'Krea 2'} is tuned for ${selectedModelSpec?.steps ?? 8} steps (4-20 supported).`} /></label>
                    <span className="nav-badge">{steps}</span>
                  </div>
                  <input
                    type="range"
                    min="4"
                    max="20"
                    value={steps}
                    onChange={(e) => setSteps(parseInt(e.target.value))}
                    className="form-range"
                  />
                </div>

                <div className="form-group">
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                    <label className="grok-section-label">CFG Scale <InfoTooltip text={`${selectedModelSpec?.label || 'Krea 2'} uses CFG ${selectedModelSpec?.cfg ?? 1.0}. Higher values degrade output.`} /></label>
                    <span className="nav-badge">{cfg}</span>
                  </div>
                  <input
                    type="range"
                    min="0.5"
                    max="3"
                    step="0.1"
                    value={cfg}
                    onChange={(e) => setCfg(parseFloat(e.target.value))}
                    className="form-range"
                  />
                </div>

                <div className="form-group">
                  <label className="grok-section-label">Seed (-1 = random) <InfoTooltip text="Use -1 for random. Set a specific seed to reproduce the exact same image." /></label>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(parseInt(e.target.value) || -1)}
                    className="form-input"
                    style={{
                      backgroundColor: '#0f0f0f',
                      border: '1px solid #333',
                      borderRadius: '6px',
                      padding: '8px',
                      width: '100%'
                    }}
                  />
                </div>
                <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', marginTop: '4px' }}>
                  Sampler / scheduler: {selectedModelSpec?.sampler} / {selectedModelSpec?.scheduler} (fixed for this model)
                </div>
              </>
            )}
          </>
        )}
      </div>

      {error && (
        <div style={{ color: '#ef4444', marginBottom: '12px', fontSize: '0.9rem' }}>
          {error}
        </div>
      )}

      <button
        className="primary-btn"
        onClick={handleGenerate}
        disabled={isGenerating || !prompt.trim()}
        style={{
          height: '48px',
          fontSize: '1rem',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '8px',
          backgroundColor: 'white',
          color: 'black'
        }}
      >
        {isGenerating ? (
          <>Queueing...</>
        ) : (
          <>
            <Sparkles size={18} />
            Generate {batchCount > 1 ? `${batchCount} Images` : 'Image'} ({batchCount})
          </>
        )}
      </button>

      {/* Queued confirmation */}
      {lastQueued && (
        <div style={{
          padding: '12px 16px',
          backgroundColor: 'rgba(34, 197, 94, 0.2)',
          border: '1px solid rgba(34, 197, 94, 0.5)',
          borderRadius: '8px',
          color: '#86efac',
          fontSize: '0.875rem',
          marginTop: '12px'
        }}>
          ✅ {lastQueued.count > 1 ? `${lastQueued.count} jobs` : 'Job'} queued! ({lastQueued.model}) - Check queue panel for progress
        </div>
      )}

      {error && (
        <div style={{
          padding: '12px 16px',
          backgroundColor: 'rgba(239, 68, 68, 0.2)',
          border: '1px solid rgba(239, 68, 68, 0.5)',
          borderRadius: '8px',
          color: '#fca5a5',
          fontSize: '0.875rem',
          marginTop: '12px'
        }}>
          {error}
        </div>
      )}
    </div>
  )
}
