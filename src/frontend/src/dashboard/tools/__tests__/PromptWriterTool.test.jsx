/** H3 Prompt Writer: mode picker, reference uploads, generation polling, editing, refine and send. */
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react'

const { apiFetchMock, uploadUserMediaMock, writeTextMock } = vi.hoisted(() => ({
  apiFetchMock: vi.fn(),
  uploadUserMediaMock: vi.fn(),
  writeTextMock: vi.fn(),
}))

vi.mock('../../../api', () => ({
  apiFetch: (...args) => apiFetchMock(...args),
  uploadUserMedia: (...args) => uploadUserMediaMock(...args),
}))

import PromptWriterTool from '../PromptWriterTool'
import { TOOL_IDS } from '../../nav'

const jsonResponse = (body) => ({ ok: true, status: 200, json: async () => body })
const errorResponse = (status, detail) => ({
  ok: false,
  status,
  json: async () => ({ detail }),
})

const makeMode = (id, label, family, overrides = {}) => ({
  id,
  label,
  family,
  requires_images: false,
  max_images: 0,
  max_videos: 0,
  max_audios: 0,
  max_total: 0,
  supports_duration: false,
  supports_aspect: false,
  ...overrides,
})

const MODES_RESPONSE = {
  modes: [
    makeMode('h3_video_t2va', 'H3 Video T2VA', 'h3_video', {
      supports_duration: true,
      supports_aspect: true,
    }),
    makeMode('h3_video_i2va', 'H3 Video I2VA', 'h3_video', {
      requires_images: true,
      max_images: 1,
      max_total: 1,
      supports_duration: true,
      supports_aspect: true,
    }),
    makeMode('h3_video_reference', 'H3 Video Reference', 'h3_video', {
      max_images: 2,
      max_videos: 1,
      max_audios: 1,
      max_total: 4,
      supports_duration: true,
      supports_aspect: true,
    }),
    makeMode('h3_image', 'H3 Image', 'h3_image', {
      max_images: 2,
      max_total: 2,
    }),
    makeMode('sequence', 'Sequence', 'sequence', { supports_duration: true }),
    makeMode('music3', 'Music 3', 'music3'),
  ],
  aspect_ratios: ['16:9', '9:16', '1:1'],
  default_duration_s: 5,
  max_duration_s: 15,
  models: [{ id: 'qwen4-35b-a3b', label: 'Qwen 4' }],
  default_model: 'qwen4-35b-a3b',
}

const deferred = () => {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

const installApi = (handlers = {}) => {
  apiFetchMock.mockImplementation(async (url, options = {}) => {
    if (url === '/v2/prompt-writer/modes') {
      if (handlers.modes) return handlers.modes(options)
      return jsonResponse(MODES_RESPONSE)
    }
    if (url === '/v2/prompt-writer/generate' && options.method === 'POST') {
      if (handlers.generate) return handlers.generate(options)
      return jsonResponse({ job_id: 'job-1', queue_position: 1 })
    }
    if (url.startsWith('/llm-job/')) {
      if (handlers.job) return handlers.job(url, options)
      return jsonResponse({ status: 'processing', queue_position: 1 })
    }
    throw new Error(`Unexpected apiFetch: ${url}`)
  })
}

const renderTool = (props = {}) => render(<PromptWriterTool pollIntervalMs={1} {...props} />)

const openTool = async () => {
  await screen.findByRole('button', { name: 'H3 Video T2VA' })
}

const selectMode = (name) => {
  fireEvent.click(screen.getByRole('button', { name }))
}

const fillBrief = (value) => {
  fireEvent.change(screen.getByLabelText('Creative brief'), { target: { value } })
}

const uploadFile = (label, file) => {
  fireEvent.change(screen.getByLabelText(label), { target: { files: [file] } })
}

const pngFile = (name) => new File(['png'], name, { type: 'image/png' })
const mp4File = (name) => new File(['mp4'], name, { type: 'video/mp4' })
const mp3File = (name) => new File(['mp3'], name, { type: 'audio/mpeg' })

const registerUploads = () => {
  uploadUserMediaMock.mockImplementation(async (mediaType, file, onProgress) => {
    if (onProgress) onProgress(100)
    return {
      url: `/user/media/${mediaType}/${file.name}`,
      filename: file.name,
    }
  })
}

const completedJob = (result) => jsonResponse({ status: 'completed', result })

beforeEach(() => {
  apiFetchMock.mockReset()
  uploadUserMediaMock.mockReset()
  writeTextMock.mockReset()
  writeTextMock.mockResolvedValue(undefined)
  Object.defineProperty(window.navigator, 'clipboard', {
    value: { writeText: writeTextMock },
    configurable: true,
  })
  installApi()
  registerUploads()
})

describe('PromptWriterTool', () => {
  it('renders modes grouped by family and switches mode-dependent controls', async () => {
    renderTool()
    await openTool()

    expect(screen.getByRole('group', { name: 'H3 Video' })).toBeInTheDocument()
    expect(screen.getByRole('group', { name: 'H3 Image' })).toBeInTheDocument()
    expect(screen.getByRole('group', { name: 'Sequence' })).toBeInTheDocument()
    expect(screen.getByRole('group', { name: 'Music 3' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'H3 Video T2VA' })).toHaveAttribute(
      'aria-pressed',
      'true'
    )

    // H3 Video: duration + aspect ratio, no reference section for T2VA.
    expect(screen.getByLabelText('Duration')).toHaveValue('5')
    expect(screen.getByRole('group', { name: 'Aspect ratio' })).toBeInTheDocument()
    expect(screen.queryByLabelText('Add images')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Model')).toHaveValue('qwen4-35b-a3b')

    // H3 Image: no duration or aspect controls.
    selectMode('H3 Image')
    expect(screen.getByRole('button', { name: 'H3 Image' })).toHaveAttribute(
      'aria-pressed',
      'true'
    )
    expect(screen.queryByLabelText('Duration')).not.toBeInTheDocument()
    expect(screen.queryByRole('group', { name: 'Aspect ratio' })).not.toBeInTheDocument()

    // Reference mode: all three reference types can be added.
    selectMode('H3 Video Reference')
    expect(screen.getByLabelText('Add images')).toBeInTheDocument()
    expect(screen.getByLabelText('Add videos')).toBeInTheDocument()
    expect(screen.getByLabelText('Add audio')).toBeInTheDocument()

    // Image-required mode blocks generation until an image is present.
    selectMode('H3 Video I2VA')
    expect(screen.getByText(/requires at least one image reference/i)).toBeInTheDocument()
    fillBrief('A paper boat drifting on a flooded street')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/needs at least one image reference/i)
    expect(apiFetchMock.mock.calls.some(([url]) => url === '/v2/prompt-writer/generate')).toBe(
      false
    )
  })

  it('keeps compact controls accessible with tooltips and a collapsible advanced section', async () => {
    const { container } = renderTool()
    await openTool()

    const modeButton = screen.getByRole('button', { name: 'H3 Video T2VA' })
    expect(modeButton.getAttribute('title')).toContain('H3 Video T2VA')
    expect(within(modeButton).queryByText('H3 Video T2VA')).not.toBeInTheDocument()

    const aspectButton = screen.getByRole('button', { name: '9:16' })
    expect(aspectButton).toHaveAttribute('title', 'Aspect ratio 9:16')
    expect(aspectButton).not.toHaveTextContent('9:16')

    // Duration uses a compact icon stepper around the slider.
    fireEvent.click(screen.getByRole('button', { name: 'Increase duration' }))
    expect(screen.getByLabelText('Duration')).toHaveValue('6')
    fireEvent.click(screen.getByRole('button', { name: 'Decrease duration' }))
    expect(screen.getByLabelText('Duration')).toHaveValue('5')

    // Model and refine controls live in a collapsible advanced section.
    const details = container.querySelector('details.pw-advanced')
    expect(details).toBeTruthy()
    expect(details.open).toBe(false)
    expect(within(details).getByLabelText('Model')).toBeInTheDocument()
    expect(within(details).getByLabelText('Refine instruction (optional)')).toBeInTheDocument()
    fireEvent.click(within(details).getByText('Model & refinement'))
    expect(details.open).toBe(true)

    selectMode('H3 Video Reference')
    const addImages = screen.getByLabelText('Add images')
    expect(addImages.closest('label').getAttribute('title')).toContain('Add images')
    expect(addImages.closest('label').querySelectorAll('span:not(.pw-sr-only)')).toHaveLength(0)
  })

  it('shows a friendly error with retry when modes cannot be loaded', async () => {
    apiFetchMock.mockRejectedValueOnce(new Error('Network down'))
    renderTool()

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/Could not load the H3 Prompt Writer modes/)
    fireEvent.click(screen.getByRole('button', { name: /Retry/i }))
    await openTool()
  })

  it('times out a hanging modes request and offers a retry', async () => {
    installApi({
      modes: (options = {}) =>
        new Promise((resolve, reject) => {
          const abort = () => {
            const error = new Error('Aborted')
            error.name = 'AbortError'
            reject(error)
          }
          if (options.signal?.aborted) abort()
          else options.signal?.addEventListener('abort', abort)
        }),
    })
    render(<PromptWriterTool pollIntervalMs={1} requestTimeoutMs={50} />)

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(
      'Could not load the H3 Prompt Writer modes: the request timed out.'
    )
    expect(screen.getByRole('button', { name: /Retry/i })).toBeInTheDocument()
  })

  it('sends a null aspect ratio when the mode offers no aspect options', async () => {
    const bodies = []
    installApi({
      modes: () =>
        jsonResponse({
          ...MODES_RESPONSE,
          aspect_ratios: [],
          modes: [
            makeMode('h3_video_t2va', 'H3 Video T2VA', 'h3_video', {
              supports_duration: true,
              supports_aspect: true,
            }),
          ],
        }),
      generate: (options) => {
        bodies.push(JSON.parse(options.body))
        return jsonResponse({ job_id: 'job-1', queue_position: 1 })
      },
      job: () => completedJob({ prompt: 'Prompt' }),
    })

    renderTool()
    await openTool()
    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await screen.findByLabelText('Generated prompt')

    expect(bodies[0].aspect_ratio).toBeNull()
  })

  it('keeps the negative prompt field mounted when cleared for a replacement', async () => {
    installApi({
      job: () => completedJob({ prompt: 'Base prompt', negative_prompt: 'blurry, low quality' }),
    })

    renderTool()
    await openTool()
    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    const field = await screen.findByLabelText('Negative prompt')
    expect(field).toHaveValue('blurry, low quality')

    fireEvent.change(field, { target: { value: '' } })

    const stillThere = screen.getByLabelText('Negative prompt')
    expect(stillThere).toHaveValue('')
    fireEvent.change(stillThere, { target: { value: 'soft focus' } })
    expect(screen.getByLabelText('Negative prompt')).toHaveValue('soft focus')
  })

  it('flags reference limits after a mode switch, blocks generate and filters the payload', async () => {
    const bodies = []
    installApi({
      generate: (options) => {
        bodies.push(JSON.parse(options.body))
        return jsonResponse({ job_id: 'job-1', queue_position: 1 })
      },
      job: () => completedJob({ prompt: 'Prompt', negative_prompt: '', mode: 'h3_video_i2va' }),
    })

    renderTool()
    await openTool()
    selectMode('H3 Video Reference')
    uploadFile('Add images', pngFile('first.png'))
    expect(await screen.findByLabelText('Name for <Picture 1>')).toHaveValue('first.png')
    uploadFile('Add images', pngFile('second.png'))
    expect(await screen.findByLabelText('Name for <Picture 2>')).toHaveValue('second.png')

    // H3 Video I2VA accepts only one image in total, so the retained pair exceeds the limit.
    selectMode('H3 Video I2VA')
    expect(
      await screen.findByText('H3 Video I2VA allows at most 1 image. Remove 1 to continue.')
    ).toBeInTheDocument()
    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    expect(bodies).toHaveLength(0)

    // Removing the excess reference unblocks generation; accepted refs are sent.
    fireEvent.click(screen.getByRole('button', { name: 'Remove <Picture 2>' }))
    await waitFor(() =>
      expect(screen.queryByText(/allows at most 1 image/)).not.toBeInTheDocument()
    )
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await screen.findByLabelText('Generated prompt')
    expect(bodies).toHaveLength(1)
    expect(bodies[0].references).toEqual([
      { kind: 'image', url: '/user/media/images/first.png', role: null, name: 'first.png' },
    ])

    // A mode that accepts no media keeps the refs on screen but sends none.
    selectMode('H3 Video T2VA')
    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await waitFor(() => expect(bodies).toHaveLength(2))
    expect(bodies[1].references).toEqual([])
  })

  it('uploads, tags, reorders, roles and removes references and enforces mode limits', async () => {
    renderTool()
    await openTool()
    selectMode('H3 Video Reference')

    // Adding three images when the mode allows two uploads only two and warns.
    const multiInput = screen.getByLabelText('Add images')
    fireEvent.change(multiInput, {
      target: { files: [pngFile('first.png'), pngFile('second.png'), pngFile('third.png')] },
    })

    expect(await screen.findByLabelText('Name for <Picture 1>')).toHaveValue('first.png')
    expect(await screen.findByLabelText('Name for <Picture 2>')).toHaveValue('second.png')
    expect(screen.getByRole('alert')).toHaveTextContent(
      /Only 2 more images fit in H3 Video Reference; 1 was not added\./
    )
    expect(uploadUserMediaMock).toHaveBeenCalledTimes(2)
    expect(uploadUserMediaMock.mock.calls[0][0]).toBe('images')
    expect(screen.queryByLabelText('Name for <Picture 3>')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Add images')).toBeDisabled()

    // Role select and editable name.
    fireEvent.change(screen.getByLabelText('Role for <Picture 1>'), {
      target: { value: 'subject' },
    })
    fireEvent.change(screen.getByLabelText('Name for <Picture 1>'), {
      target: { value: 'Hero reference' },
    })
    expect(screen.getByLabelText('Role for <Picture 1>')).toHaveValue('subject')
    expect(screen.getByLabelText('Name for <Picture 1>')).toHaveValue('Hero reference')

    // Reorder: moving the second image up renumbers the tags in order.
    fireEvent.click(screen.getByRole('button', { name: 'Move <Picture 2> up' }))
    expect(screen.getByLabelText('Name for <Picture 1>')).toHaveValue('second.png')
    expect(screen.getByLabelText('Name for <Picture 2>')).toHaveValue('Hero reference')

    // Video and audio references, with the audio context-only label.
    uploadFile('Add videos', mp4File('motion.mp4'))
    expect(await screen.findByLabelText('Name for <Video 1>')).toHaveValue('motion.mp4')
    uploadFile('Add audio', mp3File('score.mp3'))
    expect(await screen.findByLabelText('Name for <Audio 1>')).toHaveValue('score.mp3')
    expect(screen.getByText('context only — not analysed')).toBeInTheDocument()

    // Removing frees capacity again.
    fireEvent.click(screen.getByRole('button', { name: 'Remove <Picture 2>' }))
    await waitFor(() => {
      expect(screen.queryByLabelText('Name for <Picture 2>')).not.toBeInTheDocument()
    })
    expect(screen.getByLabelText('Add images')).not.toBeDisabled()
  })

  it('generates a prompt, shows loading/queue state and maps duration/aspect into the payload', async () => {
    const generateGate = deferred()
    const pollGate = deferred()
    const bodies = []
    let polled = false
    installApi({
      generate: (options) => {
        bodies.push(JSON.parse(options.body))
        return generateGate.promise
      },
      job: () => {
        if (!polled) {
          polled = true
          return pollGate.promise
        }
        return completedJob({
          prompt: 'Generated prompt text',
          negative_prompt: 'blurry',
          model: 'qwen4-35b-a3b',
          mode: 'h3_video_t2va',
        })
      },
    })

    renderTool()
    await openTool()
    fillBrief('A lighthouse at dawn')
    fireEvent.change(screen.getByLabelText('Duration'), { target: { value: '10' } })
    fireEvent.click(screen.getByRole('button', { name: '9:16' }))
    expect(screen.getByRole('button', { name: '9:16' })).toHaveAttribute('aria-pressed', 'true')

    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))

    // Loading state disables the Generate button and the controls.
    expect(await screen.findByRole('button', { name: /Generating/i })).toBeDisabled()
    expect(screen.getByLabelText('Creative brief')).toBeDisabled()
    expect(screen.getByRole('button', { name: 'H3 Video Reference' })).toBeDisabled()

    generateGate.resolve(jsonResponse({ job_id: 'job-1', queue_position: 3 }))
    expect(await screen.findByText('Queue position: 3')).toBeInTheDocument()

    pollGate.resolve(jsonResponse({ status: 'processing', queue_position: 1 }))
    const promptBox = await screen.findByLabelText('Generated prompt')
    expect(promptBox).toHaveValue('Generated prompt text')
    expect(screen.getByLabelText('Negative prompt')).toHaveValue('blurry')
    expect(screen.queryByRole('button', { name: /Generating/i })).not.toBeInTheDocument()

    expect(bodies).toHaveLength(1)
    expect(bodies[0]).toEqual({
      mode: 'h3_video_t2va',
      brief: 'A lighthouse at dawn',
      duration_s: 10,
      aspect_ratio: '9:16',
      references: [],
      model: 'qwen4-35b-a3b',
      refine_instruction: null,
      base_prompt: null,
    })
  })

  it('sends uploaded references with order, role and name in the generate payload', async () => {
    const bodies = []
    installApi({
      generate: (options) => {
        bodies.push(JSON.parse(options.body))
        return jsonResponse({ job_id: 'job-1', queue_position: 1 })
      },
      job: () => completedJob({ prompt: 'Prompt with references' }),
    })

    renderTool()
    await openTool()
    selectMode('H3 Video Reference')
    fillBrief('A quiet tram stop in the rain')

    uploadFile('Add images', pngFile('scene.png'))
    expect(await screen.findByLabelText('Name for <Picture 1>')).toHaveValue('scene.png')
    fireEvent.change(screen.getByLabelText('Role for <Picture 1>'), {
      target: { value: 'setting' },
    })
    uploadFile('Add audio', mp3File('score.mp3'))
    expect(await screen.findByLabelText('Name for <Audio 1>')).toHaveValue('score.mp3')
    fireEvent.change(screen.getByLabelText('Role for <Audio 1>'), {
      target: { value: 'sound' },
    })

    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await screen.findByLabelText('Generated prompt')

    expect(bodies[0]).toMatchObject({
      mode: 'h3_video_reference',
      references: [
        {
          kind: 'image',
          url: '/user/media/images/scene.png',
          role: 'setting',
          name: 'scene.png',
        },
        {
          kind: 'audio',
          url: '/user/media/audio/score.mp3',
          role: 'sound',
          name: 'score.mp3',
        },
      ],
    })
  })

  it('shows per-reference analysis states for image, video and audio references', async () => {
    const pollGate = deferred()
    let polled = false
    installApi({
      job: () => {
        if (!polled) {
          polled = true
          return pollGate.promise
        }
        return completedJob({
          prompt: 'Prompt with analysis',
          reference_analyses: [
            {
              reference: '<Picture 1>',
              kind: 'image',
              url: '/user/media/images/scene.png',
              role: null,
              name: 'scene.png',
              analyzed: true,
              analysis: 'Rainy tram stop at dusk',
            },
            {
              reference: '<Video 1>',
              kind: 'video',
              url: '/user/media/videos/motion.mp4',
              role: null,
              name: 'motion.mp4',
              analyzed: false,
              analysis: null,
            },
          ],
        })
      },
    })

    renderTool()
    await openTool()
    selectMode('H3 Video Reference')
    fillBrief('A quiet tram stop in the rain')

    // Upload a video before the image while the backend records stay image -> video:
    // sequential pairing would mislabel the references, per-kind pairing must not.
    uploadFile('Add videos', mp4File('motion.mp4'))
    expect(await screen.findByLabelText('Name for <Video 1>')).toHaveValue('motion.mp4')
    uploadFile('Add images', pngFile('scene.png'))
    expect(await screen.findByLabelText('Name for <Picture 1>')).toHaveValue('scene.png')
    uploadFile('Add audio', mp3File('score.mp3'))
    expect(await screen.findByLabelText('Name for <Audio 1>')).toHaveValue('score.mp3')

    // Before generating, visual references are clearly not analysed yet.
    expect(screen.getAllByText('not analysed')).toHaveLength(2)
    expect(screen.getByText('context only — not analysed')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    expect(await screen.findByRole('button', { name: /Generating/i })).toBeDisabled()
    expect(screen.getAllByText('analysing…')).toHaveLength(2)

    pollGate.resolve(jsonResponse({ status: 'processing', queue_position: 0 }))
    await screen.findByLabelText('Generated prompt')

    const pictureRow = screen.getByText('<Picture 1>').closest('li')
    expect(within(pictureRow).getByText('analysed')).toHaveAttribute(
      'title',
      expect.stringContaining('Rainy tram stop at dusk')
    )
    const videoRow = screen.getByText('<Video 1>').closest('li')
    expect(within(videoRow).getByText('not analysed')).toBeInTheDocument()
    const audioRow = screen.getByText('<Audio 1>').closest('li')
    expect(within(audioRow).getByText('context only — not analysed')).toBeInTheDocument()
  })

  it('pairs analyses by reference tag and url instead of position', async () => {
    installApi({
      job: () =>
        completedJob({
          prompt: 'Prompt with reordered analyses',
          reference_analyses: [
            {
              reference: '<Picture 2>',
              kind: 'image',
              url: '/user/media/images/second.png',
              role: null,
              name: 'second.png',
              analyzed: true,
              analysis: 'Second image analysis',
            },
            {
              kind: 'video',
              url: '/user/media/videos/motion.mp4',
              role: null,
              name: 'motion.mp4',
              analyzed: true,
              analysis: 'Motion analysis',
            },
          ],
        }),
    })

    renderTool()
    await openTool()
    selectMode('H3 Video Reference')
    fillBrief('A quiet tram stop in the rain')

    uploadFile('Add images', pngFile('first.png'))
    expect(await screen.findByLabelText('Name for <Picture 1>')).toHaveValue('first.png')
    uploadFile('Add images', pngFile('second.png'))
    expect(await screen.findByLabelText('Name for <Picture 2>')).toHaveValue('second.png')
    uploadFile('Add videos', mp4File('motion.mp4'))
    expect(await screen.findByLabelText('Name for <Video 1>')).toHaveValue('motion.mp4')

    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await screen.findByLabelText('Generated prompt')

    // <Picture 1> has no record: it must stay "not analysed" and must not show
    // the <Picture 2> analysis that a positional shift would have assigned.
    const firstRow = screen.getByText('<Picture 1>').closest('li')
    expect(within(firstRow).getByText('not analysed')).toBeInTheDocument()
    const secondRow = screen.getByText('<Picture 2>').closest('li')
    expect(within(secondRow).getByText('analysed')).toHaveAttribute(
      'title',
      expect.stringContaining('Second image analysis')
    )
    // The video record has no reference tag and matches by url.
    const videoRow = screen.getByText('<Video 1>').closest('li')
    expect(within(videoRow).getByText('analysed')).toHaveAttribute(
      'title',
      expect.stringContaining('Motion analysis')
    )
  })

  it('surfaces an unexpected job status instead of polling forever', async () => {
    let jobCalls = 0
    installApi({
      job: () => {
        jobCalls += 1
        return jsonResponse({ status: 'cancelled' })
      },
    })

    renderTool()
    await openTool()
    fillBrief('A paper boat')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('Prompt generation failed (cancelled).')
    expect(jobCalls).toBe(1)
  })

  it('stops polling when the job exceeds the poll deadline', async () => {
    let jobCalls = 0
    installApi({
      job: () => {
        jobCalls += 1
        return jsonResponse({ status: 'processing', queue_position: 0 })
      },
    })

    render(<PromptWriterTool pollIntervalMs={1} pollTimeoutMs={1} />)
    await openTool()
    fillBrief('A paper boat')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/timed out/i)
    expect(jobCalls).toBe(1)
  })

  it('aborts a stalled poll request at the deadline', async () => {
    installApi({
      job: (url, options = {}) =>
        new Promise((resolve, reject) => {
          const signal = options.signal
          const abort = () => {
            const error = new Error('Aborted')
            error.name = 'AbortError'
            reject(error)
          }
          if (signal?.aborted) abort()
          else signal?.addEventListener('abort', abort)
        }),
    })

    render(<PromptWriterTool pollIntervalMs={1} pollTimeoutMs={50} />)
    await openTool()
    fillBrief('A paper boat')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/timed out/i)
  })

  it('aborts a poll whose response body stalls at the deadline', async () => {
    installApi({
      job: (url, options = {}) =>
        Promise.resolve({
          ok: true,
          status: 200,
          json: () =>
            new Promise((resolve, reject) => {
              const abort = () => {
                const error = new Error('Aborted')
                error.name = 'AbortError'
                reject(error)
              }
              if (options.signal?.aborted) abort()
              else options.signal?.addEventListener('abort', abort)
            }),
        }),
    })

    render(<PromptWriterTool pollIntervalMs={1} pollTimeoutMs={50} />)
    await openTool()
    fillBrief('A paper boat')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/timed out/i)
  })

  it('aborts a stalled generate request before polling starts', async () => {
    installApi({
      generate: (options = {}) =>
        new Promise((resolve, reject) => {
          const abort = () => {
            const error = new Error('Aborted')
            error.name = 'AbortError'
            reject(error)
          }
          if (options.signal?.aborted) abort()
          else options.signal?.addEventListener('abort', abort)
        }),
    })

    render(<PromptWriterTool pollIntervalMs={1} requestTimeoutMs={50} />)
    await openTool()
    fillBrief('A paper boat')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(
      'Prompt generation timed out while starting the job. Try again.'
    )
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /Generate prompt/i })).toBeEnabled()
    )
  })

  it('aborts an in-flight poll request when the tool unmounts', async () => {
    let pollSignal = null
    installApi({
      job: (url, options = {}) => {
        pollSignal = options.signal
        return new Promise((resolve, reject) => {
          const abort = () => {
            const error = new Error('Aborted')
            error.name = 'AbortError'
            reject(error)
          }
          if (options.signal?.aborted) abort()
          else options.signal?.addEventListener('abort', abort)
        })
      },
    })

    const { unmount } = render(
      <PromptWriterTool pollIntervalMs={1} pollTimeoutMs={60000} />
    )
    await openTool()
    fillBrief('A paper boat')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await waitFor(() => expect(pollSignal).toBeTruthy())
    expect(pollSignal.aborted).toBe(false)

    unmount()
    expect(pollSignal.aborted).toBe(true)
  })

  it('falls back to the default poll interval when pollIntervalMs is zero', async () => {
    let jobCalls = 0
    installApi({
      job: () => {
        jobCalls += 1
        return jsonResponse({ status: 'processing', queue_position: 0 })
      },
    })

    render(<PromptWriterTool pollIntervalMs={0} pollTimeoutMs={25} />)
    await openTool()
    fillBrief('A paper boat')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/timed out/i)
    expect(jobCalls).toBe(1)
  })

  it('disables adding references while an accepted upload is in flight', async () => {
    const uploadGate = deferred()
    uploadUserMediaMock.mockImplementationOnce(() => uploadGate.promise)
    renderTool()
    await openTool()
    selectMode('H3 Image')

    uploadFile('Add images', pngFile('first.png'))
    await waitFor(() => expect(screen.getByLabelText('Add images')).toBeDisabled())

    // A second selection while the upload is in flight is refused, not added.
    uploadFile('Add images', pngFile('second.png'))
    expect(await screen.findByText('Wait for the reference uploads to finish.')).toBeInTheDocument()
    expect(uploadUserMediaMock).toHaveBeenCalledTimes(1)

    uploadGate.resolve({ url: '/user/media/images/first.png', filename: 'first.png' })
    await waitFor(() => expect(screen.getByLabelText('Add images')).toBeEnabled())
    expect(uploadUserMediaMock).toHaveBeenCalledTimes(1)
    expect(screen.getByLabelText('Name for <Picture 1>')).toHaveValue('first.png')
  })

  it('disables removing a reference while its upload is in flight', async () => {
    const uploadGate = deferred()
    uploadUserMediaMock.mockImplementationOnce(() => uploadGate.promise)
    renderTool()
    await openTool()
    selectMode('H3 Image')

    uploadFile('Add images', pngFile('first.png'))
    expect(await screen.findByText(/Uploading/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Remove <Picture 1>' })).toBeDisabled()

    uploadGate.resolve({ url: '/user/media/images/first.png', filename: 'first.png' })
    await waitFor(() =>
      expect(screen.getByRole('button', { name: 'Remove <Picture 1>' })).toBeEnabled()
    )
    expect(screen.getByLabelText('Name for <Picture 1>')).toHaveValue('first.png')
    fireEvent.click(screen.getByRole('button', { name: 'Remove <Picture 1>' }))
    await waitFor(() =>
      expect(screen.queryByRole('button', { name: 'Remove <Picture 1>' })).not.toBeInTheDocument()
    )
  })

  it('removes a reference and reports an error when an upload stalls past the deadline', async () => {
    uploadUserMediaMock.mockImplementationOnce(() => new Promise(() => {}))
    installApi({
      job: () => completedJob({ prompt: 'Prompt without the stuck reference' }),
    })
    render(<PromptWriterTool pollIntervalMs={1} uploadTimeoutMs={50} />)
    await openTool()
    selectMode('H3 Video Reference')
    fillBrief('A paper boat')

    uploadFile('Add images', pngFile('stuck.png'))
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('Could not upload stuck.png: the upload timed out')
    expect(screen.queryByLabelText('Name for <Picture 1>')).not.toBeInTheDocument()

    // The stuck upload no longer blocks generation.
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await screen.findByLabelText('Generated prompt')
  })

  it('edits, copies and sends the edited prompt to the generation tool', async () => {
    const onSendToTool = vi.fn()
    installApi({
      job: () =>
        completedJob({
          prompt: 'Original prompt',
          negative_prompt: 'low quality',
        }),
    })

    renderTool({ onSendToTool })
    await openTool()
    fillBrief('A paper boat')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))

    const promptBox = await screen.findByLabelText('Generated prompt')
    fireEvent.change(promptBox, { target: { value: 'Edited prompt' } })
    fireEvent.change(screen.getByLabelText('Negative prompt'), {
      target: { value: 'blurry, low quality' },
    })

    fireEvent.click(screen.getByRole('button', { name: /Copy prompt/i }))
    await waitFor(() => {
      expect(writeTextMock).toHaveBeenCalledWith('Edited prompt')
    })
    expect(screen.getByRole('button', { name: /Copied/i })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /Send to/i }))
    fireEvent.click(screen.getByRole('menuitem', { name: 'Text to Video' }))
    expect(onSendToTool).toHaveBeenCalledWith(TOOL_IDS.TEXT_TO_VIDEO, {
      item: {
        filename: 'prompt-writer-h3_video_t2va.txt',
        type: 'text',
      },
      workflow: {
        positive: 'Edited prompt',
        negative: 'blurry, low quality',
      },
    })
  })

  it('refines with base_prompt and refine_instruction and shows the refined result', async () => {
    const bodies = []
    let jobCalls = 0
    installApi({
      generate: (options) => {
        bodies.push(JSON.parse(options.body))
        return jsonResponse({ job_id: `job-${bodies.length}`, queue_position: 1 })
      },
      job: () => {
        jobCalls += 1
        if (jobCalls === 1) return completedJob({ prompt: 'Base prompt' })
        return completedJob({ prompt: 'Refined prompt' })
      },
    })

    renderTool()
    await openTool()
    fillBrief('A paper boat drifting in the rain')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    const promptBox = await screen.findByLabelText('Generated prompt')
    expect(promptBox).toHaveValue('Base prompt')

    // Refine is disabled until an instruction exists.
    expect(screen.getByRole('button', { name: 'Refine' })).toBeDisabled()
    fireEvent.change(promptBox, { target: { value: 'Edited base prompt' } })
    fireEvent.change(screen.getByLabelText('Refine instruction (optional)'), {
      target: { value: 'Make it moodier' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Refine' }))

    await waitFor(() => {
      expect(screen.getByLabelText('Generated prompt')).toHaveValue('Refined prompt')
    })
    expect(bodies).toHaveLength(2)
    expect(bodies[1]).toEqual({
      mode: 'h3_video_t2va',
      brief: 'A paper boat drifting in the rain',
      duration_s: 5,
      aspect_ratio: '16:9',
      references: [],
      model: 'qwen4-35b-a3b',
      refine_instruction: 'Make it moodier',
      base_prompt: 'Edited base prompt',
    })
  })

  it('shows validation and backend errors with role=alert', async () => {
    installApi({
      generate: () => errorResponse(503, 'Guardian is reloading the model'),
    })

    renderTool()
    await openTool()

    // Empty brief is rejected locally without a request.
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/creative brief/i)
    expect(apiFetchMock.mock.calls.some(([url]) => url === '/v2/prompt-writer/generate')).toBe(
      false
    )

    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('Guardian is reloading the model')
    expect(screen.queryByLabelText('Generated prompt')).not.toBeInTheDocument()
  })

  it('extracts a readable message from FastAPI validation error lists', async () => {
    installApi({
      generate: () =>
        errorResponse(422, [
          { loc: ['body', 'brief'], msg: 'Field required', type: 'missing' },
          { loc: ['body', 'mode'], msg: 'Input should be a valid string', type: 'string_type' },
        ]),
    })

    renderTool()
    await openTool()
    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('Field required')
    expect(alert).not.toHaveTextContent('loc')
  })

  it('surfaces a failed prompt job', async () => {
    installApi({
      job: () => jsonResponse({ status: 'failed', error: 'Model failed to answer' }),
    })

    renderTool()
    await openTool()
    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent('Model failed to answer')
  })

  it('surfaces upload failures and removes the failed reference', async () => {
    uploadUserMediaMock.mockRejectedValueOnce(new Error('Upload failed: 413'))

    renderTool()
    await openTool()
    selectMode('H3 Video Reference')
    uploadFile('Add images', pngFile('too-big.png'))

    const alert = await screen.findByRole('alert')
    expect(alert).toHaveTextContent(/Could not upload too-big.png/)
    expect(screen.queryByLabelText('Name for <Picture 1>')).not.toBeInTheDocument()
  })

  it('offers mode-appropriate send targets and hides them for music modes', async () => {
    const onSendToTool = vi.fn()
    installApi({
      job: () => completedJob({ prompt: 'Music caption' }),
    })

    renderTool({ onSendToTool })
    await openTool()
    selectMode('Music 3')
    fillBrief('A slow piano intro')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await screen.findByLabelText('Generated prompt')

    const resultCard = screen.getByLabelText('Generated prompt').closest('.pw-result-card')
    expect(within(resultCard).queryByRole('button', { name: /Send to/i })).not.toBeInTheDocument()
  })

  it('clears the previous result when the writing mode changes', async () => {
    const onSendToTool = vi.fn()
    installApi({
      job: () => completedJob({ prompt: 'An image prompt', mode: 'h3_image' }),
    })

    renderTool({ onSendToTool })
    await openTool()
    selectMode('H3 Image')
    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await screen.findByLabelText('Generated prompt')

    selectMode('H3 Video T2VA')

    expect(screen.queryByLabelText('Generated prompt')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Send to/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Refine' })).not.toBeInTheDocument()
  })

  it('offers only Text to Image for image modes and only Text to Video for video modes', async () => {
    const onSendToTool = vi.fn()
    installApi({
      job: () => completedJob({ prompt: 'A lighthouse at dawn' }),
    })

    renderTool({ onSendToTool })
    await openTool()
    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await screen.findByLabelText('Generated prompt')
    fireEvent.click(screen.getByRole('button', { name: /Send to/i }))

    expect(screen.getByRole('menuitem', { name: 'Text to Video' })).toBeInTheDocument()
    expect(screen.queryByRole('menuitem', { name: 'Text to Image' })).not.toBeInTheDocument()

    selectMode('H3 Image')
    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await screen.findByLabelText('Generated prompt')
    fireEvent.click(screen.getByRole('button', { name: /Send to/i }))

    expect(screen.getByRole('menuitem', { name: 'Text to Image' })).toBeInTheDocument()
    expect(screen.queryByRole('menuitem', { name: 'Text to Video' })).not.toBeInTheDocument()
  })

  it('closes the send menu on an outside pointerdown, Escape, or focus leaving it', async () => {
    const onSendToTool = vi.fn()
    installApi({
      job: () => completedJob({ prompt: 'A lighthouse at dawn' }),
    })

    renderTool({ onSendToTool })
    await openTool()
    fillBrief('A lighthouse at dawn')
    fireEvent.click(screen.getByRole('button', { name: /Generate prompt/i }))
    await screen.findByLabelText('Generated prompt')
    const sendToggle = screen.getByRole('button', { name: /Send to/i })
    const promptArea = screen.getByLabelText('Generated prompt')

    fireEvent.click(sendToggle)
    expect(screen.getByRole('menu')).toBeInTheDocument()
    fireEvent.pointerDown(promptArea)
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()

    fireEvent.click(sendToggle)
    expect(screen.getByRole('menu')).toBeInTheDocument()
    fireEvent.keyDown(document.body, { key: 'Escape' })
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()

    fireEvent.click(sendToggle)
    expect(screen.getByRole('menu')).toBeInTheDocument()
    fireEvent.blur(sendToggle, { relatedTarget: promptArea })
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
  })
})
