/** H3 multi-scene sequence UI: scene editor, payload, polling and result. */
import { describe, expect, it, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

const { apiFetchMock, pickerSelection } = vi.hoisted(() => ({
  apiFetchMock: vi.fn(),
  pickerSelection: { items: [] },
}))

vi.mock('../../../api', () => ({
  apiFetch: (...args) => apiFetchMock(...args),
}))
vi.mock('../../../contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'user-1' }, requestLogin: vi.fn() }),
}))
vi.mock('../../../contexts/NSFWContext', () => ({
  useNSFW: () => ({ nsfwEnabled: false }),
}))
vi.mock('../../../hooks/useGeneration', () => ({
  default: () => ({ generate: vi.fn(), loading: false, error: null }),
}))
vi.mock('../../../components/InfoTooltip', () => ({
  default: ({ text, ariaLabel }) => (
    <span
      data-testid="info-tooltip"
      title={text}
      role="button"
      tabIndex={0}
      aria-label={ariaLabel || 'More information'}
    />
  ),
}))
vi.mock('../MyMediaTool', () => ({
  default: ({ selectionMode, multiSelect, onSelectItems }) => {
    if (!selectionMode || !multiSelect || typeof onSelectItems !== 'function') return null
    return (
      <button type="button" onClick={() => onSelectItems(pickerSelection.items)}>
        mock-pick-selected
      </button>
    )
  },
}))

import VideoToVideoTool from '../VideoToVideoTool'

  const jsonResponse = (body) => ({ ok: true, status: 200, json: async () => body })
  const errorResponse = (status, detail) => ({
    ok: false,
    status,
    json: async () => ({ detail }),
  })

const completedSequence = (scenes) => ({
  sequence_id: 'h3seq-test',
  status: 'completed',
  scenes: scenes.map((scene, index) => ({
    index,
    prompt: scene.prompt,
    duration_seconds: scene.duration_seconds,
    frames: 124,
    status: 'completed',
  })),
  progress: {
    completed_scenes: scenes.length,
    total_scenes: scenes.length,
    completed_duration_seconds: scenes.reduce((sum, scene) => sum + scene.duration_seconds, 0),
    total_duration_seconds: scenes.reduce((sum, scene) => sum + scene.duration_seconds, 0),
    total_frames: scenes.length * 124,
  },
  credits_used: scenes.length * 5,
  result: {
    url: '/user/media/r2v_sequences/h3seq-test.mp4',
    signed_url: 'https://storage.example.invalid/h3seq-test.mp4?sig=1',
    filename: 'h3seq-test.mp4',
    scene_count: scenes.length,
    duration_seconds: scenes.reduce((sum, scene) => sum + scene.duration_seconds, 0),
    size_bytes: 1024 * 1024,
  },
  error: null,
})

const addImage = (container) => {
  const input = container.querySelector('input[type="file"][accept="image/png,image/jpeg,image/webp"]')
  fireEvent.change(input, {
    target: { files: [new File(['img'], 'picture.png', { type: 'image/png' })] },
  })
}

const addVideo = (container) => {
  const input = container.querySelector('input[type="file"][accept="video/*"]')
  fireEvent.change(input, {
    target: { files: [new File(['vid'], 'shared.mp4', { type: 'video/mp4' })] },
  })
}

const addSceneFile = (container, sceneId, kind, file) => {
  const input = container.querySelector(`#h3-scene-media-${sceneId}-${kind}`)
  expect(input).toBeTruthy()
  fireEvent.change(input, { target: { files: [file] } })
}

const addSceneImage = (container, sceneId, name = 'scene.png') =>
  addSceneFile(
    container,
    sceneId,
    'images',
    new File(['scene-img'], name, { type: 'image/png' })
  )

const addSceneVideo = (container, sceneId, name = 'scene.mp4') =>
  addSceneFile(
    container,
    sceneId,
    'videos',
    new File(['scene-vid'], name, { type: 'video/mp4' })
  )

const addSceneAudio = (container, sceneId, name = 'scene.mp3') =>
  addSceneFile(
    container,
    sceneId,
    'audios',
    new File(['scene-audio'], name, { type: 'audio/mpeg' })
  )

const switchToSequence = () => {
  fireEvent.click(screen.getByRole('button', { name: /Multi-scene sequence/i }))
}

const fillScenePrompts = (first = 'Scene one', second = 'Scene two') => {
  fireEvent.change(screen.getByPlaceholderText(/Describe scene 1/), {
    target: { value: first },
  })
  fireEvent.change(screen.getByPlaceholderText(/Describe scene 2/), {
    target: { value: second },
  })
}

const h3LorasResponse = () => ({
  by_category: {
    'minimax-h3': [
      { name: 'LoRA A', path: 'loras/a.safetensors', size_mb: 100, nsfw: false },
      { name: 'LoRA B', path: 'loras/b.safetensors', size_mb: 200, nsfw: false },
    ],
  },
})

const addGlobalLora = async (loraPath) => {
  fireEvent.click(screen.getByRole('button', { name: /^LoRA Stack/ }))
  fireEvent.click(screen.getByText('+ Add LoRA'))
  const select = screen.getByLabelText('Global LoRA 1 name')
  await waitFor(() =>
    expect(select.querySelector(`option[value="${loraPath}"]`)).toBeTruthy()
  )
  fireEvent.change(select, { target: { value: loraPath } })
}

  describe('VideoToVideoTool H3 sequence mode', () => {
        let postBodies
          let sequenceResponse
          let h3ConfigResponse
          let sequenceStatusResponses
          let sequencePostGate
          let h3ConfigGate
          let lorasResponse
          let regenerateCalls
          let regenerateResponse
          let mediaFetchGate

    beforeEach(() => {
      window.sessionStorage.clear()
      pickerSelection.items = []
      mediaFetchGate = null
      postBodies = []
          sequenceResponse = null
            h3ConfigResponse = null
            sequenceStatusResponses = []
            sequencePostGate = null
            h3ConfigGate = null
            lorasResponse = {}
            regenerateCalls = []
            regenerateResponse = null
      apiFetchMock.mockReset()
      apiFetchMock.mockImplementation(async (url, options) => {
        if (url === '/loras') return jsonResponse(lorasResponse)
          if (url === '/v2/h3/config') {
            if (h3ConfigGate) return h3ConfigGate
            return jsonResponse(h3ConfigResponse || {})
          }
        if (url === '/v2/h3/sequence' && options?.method === 'POST') {
          postBodies.push(JSON.parse(options.body))
          if (sequencePostGate) return sequencePostGate
          return jsonResponse({
          sequence_id: 'h3seq-test',
          status: 'queued',
          scenes: [],
          progress: {
            completed_scenes: 0,
            total_scenes: 2,
            completed_duration_seconds: 0,
            total_duration_seconds: 10,
          },
          credits_used: 0,
          })
        }
        if (url === '/v2/h3/sequence/h3seq-test') {
          if (sequenceStatusResponses.length > 0) {
            return sequenceStatusResponses.shift()
          }
          return jsonResponse(
          sequenceResponse || {
            sequence_id: 'h3seq-test',
            status: 'running',
            scenes: [],
            progress: {
              completed_scenes: 0,
              total_scenes: 2,
              completed_duration_seconds: 0,
              total_duration_seconds: 10,
            },
            credits_used: 0,
          }
        )
      }
        if (url.startsWith('/media/')) {
          if (mediaFetchGate) return mediaFetchGate
          const mediaType = url.endsWith('.mp4')
            ? 'video/mp4'
            : url.endsWith('.mp3')
              ? 'audio/mpeg'
              : 'image/png'
          const mediaBody = url.endsWith('.mp4')
            ? 'picked-video'
            : url.endsWith('.mp3')
              ? 'picked-audio'
              : 'picked'
          return {
            ok: true,
            status: 200,
            blob: async () => new Blob([mediaBody], { type: mediaType }),
          }
        }
        const regenerateMatch = url.match(
          /^\/v2\/h3\/sequence\/h3seq-test\/scenes\/(\d+)\/regenerate$/
        )
        if (regenerateMatch && options?.method === 'POST') {
          const body = JSON.parse(options.body)
          const sceneIndex = Number(regenerateMatch[1])
          regenerateCalls.push({ sceneIndex, body })
          if (regenerateResponse) return regenerateResponse
          return jsonResponse({
            sequence_id: 'h3seq-test',
            status: 'running',
            scene_index: sceneIndex,
            prompt: body.prompt,
            estimated_credits: 5,
            eta: null,
          })
        }
      return jsonResponse({})
    })
  })

  it('submits shared references and scene prompts, then renders the stitched result', async () => {
    sequenceResponse = completedSequence([
      { prompt: 'Scene one prompt', duration_seconds: 5 },
      { prompt: 'Scene two prompt', duration_seconds: 5 },
    ])
    const { container } = render(<VideoToVideoTool />)
    addImage(container)
    switchToSequence()

    fireEvent.change(screen.getByPlaceholderText(/Describe scene 1/), {
      target: { value: 'Scene one prompt' },
    })
    fireEvent.change(screen.getByPlaceholderText(/Describe scene 2/), {
      target: { value: 'Scene two prompt' },
    })

    const generate = screen.getByRole('button', { name: /Generate Sequence/i })
    expect(generate.disabled).toBe(false)
    fireEvent.click(generate)

    await waitFor(() => expect(postBodies).toHaveLength(1))
    const body = postBodies[0]
    expect(body.scenes).toEqual([
      {
        prompt: 'Scene one prompt',
        duration_seconds: 5,
        loras: null,
        continue_from_previous_frame: null,
      },
      {
        prompt: 'Scene two prompt',
        duration_seconds: 5,
        loras: null,
        continue_from_previous_frame: null,
      },
    ])
    expect(body.input_images).toHaveLength(1)
    expect(body.input_images[0]).toMatch(/^data:image\/png;base64,/)
    expect(body.input_videos).toEqual([])
    expect(body.input_audios).toEqual([])
    expect(body.adapter_hint).toBe('minimax-h3-cloud-r2v')
    expect(body.aspect_ratio).toBe('16:9')
    expect(body.megapixels).toBe(0.4)
    expect(body.quality_mode).toBe('draft')
    expect(body.steps).toBe(4)

    await waitFor(() => expect(container.querySelector('video')).toBeTruthy())
    expect(container.querySelector('video').getAttribute('src')).toBe(
      'https://storage.example.invalid/h3seq-test.mp4?sig=1'
    )
    expect(screen.getByText(/2 scenes · 10\.0s/)).toBeTruthy()
    expect(screen.getByRole('link', { name: /Download stitched video/i }).getAttribute('href')).toBe(
      'https://storage.example.invalid/h3seq-test.mp4?sig=1'
    )
    expect(
      screen.queryByText(
        /remaining for|Stitching final video|Time estimate appears|Estimating remaining time/
      )
    ).toBeNull()
    expect(window.sessionStorage.getItem('oelala_h3_sequence_id')).toBe('h3seq-test')
    expect(
      screen.queryByText(/Restored sequence: reference media is not stored with the sequence/)
    ).toBeNull()
  })

  it('restores a sequence from sessionStorage after a page refresh', async () => {
    sequenceResponse = completedSequence([
      { prompt: 'Scene one prompt', duration_seconds: 5 },
      { prompt: 'Scene two prompt', duration_seconds: 5 },
    ])
    window.sessionStorage.setItem('oelala_h3_sequence_id', 'h3seq-test')
    const { container } = render(<VideoToVideoTool />)

    await waitFor(() => expect(container.querySelector('video')).toBeTruthy())
    expect(screen.getByText('h3seq-test')).toBeTruthy()
    expect(screen.getByText('2/8 scenes')).toBeTruthy()
    expect(
      screen.getByText(/Restored sequence: reference media is not stored with the sequence/)
    ).toBeTruthy()
    expect(container.querySelector('video').getAttribute('src')).toBe(
      'https://storage.example.invalid/h3seq-test.mp4?sig=1'
    )
  })

    it('starts with two scenes, adds up to eight and updates the credit estimate', () => {
    render(<VideoToVideoTool />)
    switchToSequence()
    expect(screen.getByText('2/8 scenes')).toBeTruthy()
    expect(
      screen.getByText((_, el) => el?.tagName === 'SPAN' && el.textContent.includes('Total ≈ 10 credits'))
    ).toBeTruthy()

    const durationControl = screen.getByLabelText('Scene 1 duration')
    expect(durationControl.getAttribute('type')).toBe('range')
    fireEvent.change(durationControl, { target: { value: '10' } })
    expect(
      screen.getByText((_, el) => el?.tagName === 'SPAN' && el.textContent.includes('Total ≈ 20 credits'))
    ).toBeTruthy()
    expect(screen.getAllByText('10s · 243f · ~15 credits').length).toBeGreaterThan(0)

    const add = screen.getByRole('button', { name: /Add scene/i })
    for (let i = 0; i < 6; i += 1) fireEvent.click(add)
    expect(screen.getByText('8/8 scenes')).toBeTruthy()
    expect(add.disabled).toBe(true)

    const removes = screen.getAllByTitle('Remove this scene')
    expect(removes).toHaveLength(8)
    fireEvent.click(removes[7])
      expect(screen.getByText('7/8 scenes')).toBeTruthy()
    })

    it('shows no credit estimate when using the local Windows PC adapter', () => {
      render(<VideoToVideoTool />)
      switchToSequence()
      fireEvent.click(screen.getByRole('button', { name: /Windows PC/i }))

      expect(screen.queryByText(/Total ≈/)).toBeNull()
      expect(screen.getByText(/Local run · no credits/)).toBeTruthy()
      expect(screen.getAllByText(/5s · 124f · local/).length).toBeGreaterThan(0)
      expect(
        screen.getByRole('button', { name: /Generate Sequence.*local, no credits/ })
      ).toBeTruthy()
    })

    it('uses runtime H3 config for limits, scene bounds and credits', async () => {
      h3ConfigResponse = {
        min_scenes: 2,
        max_scenes: 3,
        min_scene_seconds: 6,
        max_scene_seconds: 8,
        default_scene_seconds: 6,
        max_reference_images: 2,
        max_reference_videos: 1,
        max_reference_audios: 1,
        max_reference_total: 3,
        credit_tiers: {
          local: [{ max_frames: null, credits: 2 }],
          cloud: [{ max_frames: null, credits: 9 }],
        },
      }
      render(<VideoToVideoTool />)
      switchToSequence()

      await waitFor(() => expect(screen.getByText('2/3 scenes')).toBeTruthy())
      expect(
        screen.getByTitle(/Combine up to 2 pictures, 1 videos and 1 audio clips \(3 files total\)/)
      ).toBeTruthy()
      expect(screen.getByText('0/3 files')).toBeTruthy()
      const durationControl = screen.getByLabelText('Scene 1 duration')
      expect(durationControl.getAttribute('type')).toBe('range')
      expect(durationControl.value).toBe('6')
      expect(durationControl.min).toBe('6')
      expect(durationControl.max).toBe('8')
      expect(
        screen.getByText(
          (_, el) => el?.tagName === 'SPAN' && el.textContent.includes('Total ≈ 18 credits')
        )
      ).toBeTruthy()
      expect(screen.getAllByText('6s · 158f · ~9 credits').length).toBeGreaterThan(0)
      expect(screen.getAllByText('158 frames · 6.6s at 24 fps').length).toBeGreaterThan(0)
      fireEvent.change(durationControl, { target: { value: '8' } })
      expect(durationControl.value).toBe('8')
      expect(screen.getAllByText('8s · 192f · ~9 credits').length).toBeGreaterThan(0)
      expect(screen.getAllByText('192 frames · 8.0s at 24 fps').length).toBeGreaterThan(0)

      fireEvent.click(screen.getByRole('button', { name: /Windows PC/i }))
      expect(
        screen.getByText(
          (_, el) => el?.tagName === 'SPAN' && el.textContent.includes('Total ≈ 4 credits')
        )
      ).toBeTruthy()
      expect(screen.queryByText(/no credits/)).toBeNull()
    })

      it('requires a visual reference and prompts before starting a sequence', () => {
    render(<VideoToVideoTool />)
    switchToSequence()
    const generate = screen.getByRole('button', { name: /Generate Sequence/i })
    expect(generate.disabled).toBe(true)

    fireEvent.change(screen.getByPlaceholderText(/Describe scene 1/), {
      target: { value: 'Scene one' },
    })
    fireEvent.change(screen.getByPlaceholderText(/Describe scene 2/), {
      target: { value: 'Scene two' },
    })
        expect(generate.disabled).toBe(true)
      })

      it('releases the form and clears the stored id when the sequence is gone', async () => {
        sequenceStatusResponses = [errorResponse(404, 'Sequence not found')]
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 1/), {
          target: { value: 'Scene one' },
        })
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 2/), {
          target: { value: 'Scene two' },
        })
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() =>
          expect(screen.getByText(/Sequence status failed: Sequence not found/)).toBeTruthy()
        )
        expect(screen.getByRole('button', { name: /Multi-scene sequence/i }).disabled).toBe(false)
        expect(window.sessionStorage.getItem('oelala_h3_sequence_id')).toBeNull()
        expect(screen.queryByText('h3seq-test')).toBeNull()
      })

      it('clears a transient poll error once the sequence status succeeds', async () => {
        h3ConfigResponse = { sequence_status_poll_seconds: 0.2 }
        sequenceStatusResponses = [
          errorResponse(503, 'Store temporarily unavailable'),
          jsonResponse(
            completedSequence([
              { prompt: 'Scene one', duration_seconds: 5 },
              { prompt: 'Scene two', duration_seconds: 5 },
            ])
          ),
        ]
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 1/), {
          target: { value: 'Scene one' },
        })
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 2/), {
          target: { value: 'Scene two' },
        })
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() =>
          expect(screen.getByText(/Sequence status failed: Store temporarily unavailable/)).toBeTruthy()
        )
        await waitFor(() => expect(container.querySelector('video')).toBeTruthy())
        expect(screen.queryByText(/Sequence status failed/)).toBeNull()
      })

      it('disables mode switching while a sequence submit is in flight', async () => {
        let resolvePost
        sequencePostGate = new Promise((resolve) => {
          resolvePost = resolve
        })
        sequenceResponse = completedSequence([
          { prompt: 'Scene one', duration_seconds: 5 },
          { prompt: 'Scene two', duration_seconds: 5 },
        ])
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 1/), {
          target: { value: 'Scene one' },
        })
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 2/), {
          target: { value: 'Scene two' },
        })
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(screen.getByRole('button', { name: /Single clip/i }).disabled).toBe(true)
        expect(
          screen.getByRole('button', { name: /Multi-scene sequence/i }).disabled
        ).toBe(true)

        resolvePost(
          jsonResponse({
            sequence_id: 'h3seq-test',
            status: 'queued',
            scenes: [],
            progress: {
              completed_scenes: 0,
              total_scenes: 2,
              completed_duration_seconds: 0,
              total_duration_seconds: 10,
            },
            credits_used: 0,
          })
        )
        await waitFor(() => expect(container.querySelector('video')).toBeTruthy())
      })

      it('disables sequence submit when runtime config lowers reference limits', async () => {
        let resolveConfig
        h3ConfigGate = new Promise((resolve) => {
          resolveConfig = resolve
        })
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        addImage(container)
        switchToSequence()
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 1/), {
          target: { value: 'Scene one' },
        })
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 2/), {
          target: { value: 'Scene two' },
        })
        const generate = screen.getByRole('button', { name: /Generate Sequence/i })
        expect(generate.disabled).toBe(false)

        resolveConfig(
          jsonResponse({
            max_reference_images: 1,
            max_reference_total: 1,
          })
        )
        await waitFor(() => expect(generate.disabled).toBe(true))
        expect(screen.getByText('2/1 files')).toBeTruthy()
      })

      it('keeps continuity from the previous frame off by default and sends false', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        const toggle = screen.getByRole('checkbox', {
          name: /Continue from previous scene's last frame/,
        })
        expect(toggle.checked).toBe(false)
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].continue_from_previous_frame).toBe(false)
      })

      it('sends continue_from_previous_frame: true when the toggle is checked', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        const toggle = screen.getByRole('checkbox', {
          name: /Continue from previous scene's last frame/,
        })
        fireEvent.click(toggle)
        expect(toggle.checked).toBe(true)
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].continue_from_previous_frame).toBe(true)
      })

      it('disables the continuity toggle and slider while a sequence is active', async () => {
        sequenceResponse = {
          sequence_id: 'h3seq-test',
          status: 'running',
          continue_from_previous_frame: true,
          scenes: [],
          progress: {
            completed_scenes: 0,
            total_scenes: 2,
            completed_duration_seconds: 0,
            total_duration_seconds: 10,
          },
          credits_used: 0,
        }
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        const toggle = screen.getByRole('checkbox', {
          name: /Continue from previous scene's last frame/,
        })
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() => {
          expect(toggle.disabled).toBe(true)
          expect(toggle.checked).toBe(true)
        })
        expect(screen.getByLabelText('Scene 1 duration').disabled).toBe(true)
      })

      it('sends a per-scene continuity override while keeping the global default', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        const globalToggle = screen.getByRole('checkbox', {
          name: /Continue from previous scene's last frame/,
        })
        expect(globalToggle.checked).toBe(false)
        const scene2Toggle = screen.getByLabelText('Continue from previous scene for scene 2')
        expect(scene2Toggle.checked).toBe(false)
        fireEvent.click(scene2Toggle)
        expect(scene2Toggle.checked).toBe(true)

        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].continue_from_previous_frame).toBe(false)
        expect(postBodies[0].scenes[0].continue_from_previous_frame).toBeNull()
        expect(postBodies[0].scenes[1].continue_from_previous_frame).toBe(true)
      })

      it('keeps per-scene continuity inheriting the global default', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        const globalToggle = screen.getByRole('checkbox', {
          name: /Continue from previous scene's last frame/,
        })
        const scene2Toggle = screen.getByLabelText('Continue from previous scene for scene 2')
        fireEvent.click(globalToggle)
        expect(globalToggle.checked).toBe(true)
        expect(scene2Toggle.checked).toBe(true)

        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].continue_from_previous_frame).toBe(true)
        expect(postBodies[0].scenes[0].continue_from_previous_frame).toBeNull()
        expect(postBodies[0].scenes[1].continue_from_previous_frame).toBeNull()
      })

      it('enables and submits a sequence whose scenes all override media without shared references', async () => {
        const { container } = render(<VideoToVideoTool />)
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 1'))
        addSceneImage(container, 1, 'scene1.png')
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        addSceneImage(container, 2, 'scene2.png')
        fillScenePrompts()

        const generate = screen.getByRole('button', { name: /Generate Sequence/i })
        expect(generate.disabled).toBe(false)
        fireEvent.click(generate)

        await waitFor(() => expect(postBodies).toHaveLength(1))
        const body = postBodies[0]
        expect(body.input_images).toEqual([])
        expect(body.input_videos).toEqual([])
        expect(body.input_audios).toEqual([])
        expect(body.scenes[0].input_images).toEqual([
          `data:image/png;base64,${btoa('scene-img')}`,
        ])
        expect(body.scenes[1].input_images).toEqual([
          `data:image/png;base64,${btoa('scene-img')}`,
        ])
      })

      it('gives the first scene no continuity control and only a muted note', () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        expect(
          screen.queryByLabelText('Continue from previous scene for scene 1')
        ).toBeNull()
        expect(screen.getByText('First scene — no previous frame to continue from.')).toBeTruthy()
        expect(
          screen.getByLabelText('Continue from previous scene for scene 2')
        ).toBeTruthy()
      })

      it('resets a per-scene continuity override back to the default with Use default', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        const scene2Toggle = screen.getByLabelText('Continue from previous scene for scene 2')
        fireEvent.click(scene2Toggle)
        expect(scene2Toggle.checked).toBe(true)
        const useDefault = screen.getByLabelText('Use default continuity for scene 2')
        fireEvent.click(useDefault)
        expect(scene2Toggle.checked).toBe(false)
        expect(screen.queryByLabelText('Use default continuity for scene 2')).toBeNull()

        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].scenes[1].continue_from_previous_frame).toBeNull()
      })

      it('disables per-scene continuity controls while a sequence is active', async () => {
        sequenceResponse = {
          sequence_id: 'h3seq-test',
          status: 'running',
          scenes: [],
          progress: {
            completed_scenes: 0,
            total_scenes: 2,
            completed_duration_seconds: 0,
            total_duration_seconds: 10,
          },
          credits_used: 0,
        }
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        const scene2Toggle = screen.getByLabelText('Continue from previous scene for scene 2')
        fireEvent.click(scene2Toggle)
        expect(screen.getByLabelText('Use default continuity for scene 2')).toBeTruthy()
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() => {
          expect(screen.getByLabelText('Continue from previous scene for scene 2').disabled).toBe(true)
          expect(screen.getByLabelText('Use default continuity for scene 2').disabled).toBe(true)
        })
        expect(
          screen.getByRole('checkbox', {
            name: /Continue from previous scene's last frame/,
          }).disabled
        ).toBe(true)
      })

      it('uses the duration slider value in the sequence payload', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        const slider = screen.getByLabelText('Scene 1 duration')
        expect(slider.getAttribute('type')).toBe('range')
        expect(slider.min).toBe('5')
        expect(slider.max).toBe('15')
        fireEvent.change(slider, { target: { value: '10' } })
        expect(slider.value).toBe('10')
        expect(screen.getAllByText('10s · 243f · ~15 credits').length).toBeGreaterThan(0)
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].scenes[0].duration_seconds).toBe(10)
      })

      it('shows the ETA remaining time from the sequence status response', async () => {
        const runningWithEta = {
          sequence_id: 'h3seq-test',
          status: 'running',
          scenes: [],
          progress: {
            completed_scenes: 1,
            total_scenes: 2,
            completed_duration_seconds: 5,
            total_duration_seconds: 10,
          },
          credits_used: 5,
          eta: {
            available: true,
            phase: 'generating',
            estimated_remaining_seconds: 125,
            estimated_completion_at: null,
            completed_scene_samples: 1,
            scenes_remaining: 1,
          },
        }
        sequenceStatusResponses = [jsonResponse(runningWithEta)]
        sequenceResponse = runningWithEta
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() =>
          expect(screen.getByText('~2m 5s remaining for 1 scene')).toBeTruthy()
        )
      })

      it('shows the stitching message while the final video is stitched', async () => {
        sequenceResponse = {
          sequence_id: 'h3seq-test',
          status: 'stitching',
          scenes: [],
          progress: {
            completed_scenes: 2,
            total_scenes: 2,
            completed_duration_seconds: 10,
            total_duration_seconds: 10,
          },
          credits_used: 10,
          eta: {
            available: false,
            phase: 'stitching',
            estimated_remaining_seconds: null,
            estimated_completion_at: null,
            completed_scene_samples: 2,
            scenes_remaining: 0,
          },
        }
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() => expect(screen.getByText('Stitching final video…')).toBeTruthy())
      })

      it('shows the waiting message before the first scene finishes without an ETA', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() =>
          expect(screen.getByText('Time estimate appears after the first scene finishes.')).toBeTruthy()
        )
      })

      it('sends the global LoRA default and per-scene overrides in the sequence payload', async () => {
        lorasResponse = h3LorasResponse()
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        await addGlobalLora('loras/a.safetensors')
        switchToSequence()

        fireEvent.click(screen.getByLabelText('Override LoRAs for scene 1'))
        const sceneSelect = screen.getByLabelText('Scene 1 LoRA 1 name')
        expect(sceneSelect.value).toBe('loras/a.safetensors')
        fireEvent.change(sceneSelect, { target: { value: 'loras/b.safetensors' } })

        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].loras).toEqual([
          expect.objectContaining({ name: 'loras/a.safetensors' }),
        ])
        expect(postBodies[0].scenes[0].loras).toEqual([
          expect.objectContaining({ name: 'loras/b.safetensors' }),
        ])
        expect(postBodies[0].scenes[1].loras).toBeNull()
      })

      it('resets a scene override back to the default with Use default', async () => {
        lorasResponse = h3LorasResponse()
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        await addGlobalLora('loras/a.safetensors')
        switchToSequence()

        fireEvent.click(screen.getByLabelText('Override LoRAs for scene 1'))
        expect(screen.getByLabelText('Scene 1 LoRA 1 name')).toBeTruthy()
        fireEvent.click(screen.getByLabelText('Use default LoRAs for scene 1'))
        expect(screen.queryByLabelText('Scene 1 LoRA 1 name')).toBeNull()
        expect(
          screen.getAllByText(/LoRA Stack — using default \(1 active\)/).length
        ).toBeGreaterThan(0)

        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].scenes[0].loras).toBeNull()
        expect(postBodies[0].loras).toEqual([
          expect.objectContaining({ name: 'loras/a.safetensors' }),
        ])
      })

      it('copies the global stack on override and keeps the copy independent', async () => {
        lorasResponse = h3LorasResponse()
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        await addGlobalLora('loras/a.safetensors')
        fireEvent.change(screen.getByLabelText('Global LoRA 1 strength'), {
          target: { value: '0.5' },
        })
        switchToSequence()

        fireEvent.click(screen.getByLabelText('Override LoRAs for scene 1'))
        const sceneStrength = screen.getByLabelText('Scene 1 LoRA 1 strength')
        expect(screen.getByLabelText('Scene 1 LoRA 1 name').value).toBe('loras/a.safetensors')
        expect(sceneStrength.value).toBe('0.5')
        fireEvent.change(sceneStrength, { target: { value: '0.25' } })
        expect(screen.getByLabelText('Global LoRA 1 strength').value).toBe('0.5')

        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].scenes[0].loras).toEqual([
          expect.objectContaining({ name: 'loras/a.safetensors', strength: 0.25 }),
        ])
        expect(postBodies[0].loras).toEqual([
          expect.objectContaining({ name: 'loras/a.safetensors', strength: 0.5 }),
        ])
      })

      it('sends an empty per-scene LoRA list when overriding an empty global stack', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()

        fireEvent.click(screen.getByLabelText('Override LoRAs for scene 1'))
        expect(screen.getByText(/LoRA Stack — 0 active/)).toBeTruthy()
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].scenes[0].loras).toEqual([])
        expect(postBodies[0].loras).toBeUndefined()
      })

      it('disables global and per-scene LoRA controls while a sequence is active', async () => {
        lorasResponse = h3LorasResponse()
        sequenceResponse = {
          sequence_id: 'h3seq-test',
          status: 'running',
          scenes: [],
          progress: {
            completed_scenes: 0,
            total_scenes: 2,
            completed_duration_seconds: 0,
            total_duration_seconds: 10,
          },
          credits_used: 0,
        }
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        await addGlobalLora('loras/a.safetensors')
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override LoRAs for scene 1'))
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() =>
          expect(screen.getByLabelText('Scene 1 LoRA 1 name').disabled).toBe(true)
        )
        expect(screen.getByLabelText('Scene 1 LoRA 1 strength').disabled).toBe(true)
        expect(screen.getByLabelText('Toggle LoRAs for scene 1').disabled).toBe(true)
        expect(screen.getByLabelText('Use default LoRAs for scene 1').disabled).toBe(true)
        expect(screen.getByLabelText('Override LoRAs for scene 2').disabled).toBe(true)
      expect(screen.getByLabelText('Global LoRA 1 name').disabled).toBe(true)
      expect(screen.getByLabelText('Global LoRA 1 strength').disabled).toBe(true)
    })

      it('overrides reference media for one scene and sends its own refs in the payload', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        expect(screen.getAllByText('Shared media')).toHaveLength(2)

        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        expect(screen.queryByLabelText('Override media for scene 2')).toBeNull()
        expect(screen.getByLabelText('Use shared media for scene 2')).toBeTruthy()
        expect(screen.getByText(/1\/9 img · 0\/3 vid · 0\/3 aud/)).toBeTruthy()

        fireEvent.click(screen.getByLabelText('Pick media for scene 2 from My Creations'))
        expect(screen.getByText('Select reference media for scene 2')).toBeTruthy()
        fireEvent.click(screen.getByRole('button', { name: 'Close' }))
        expect(screen.queryByText('Select reference media for scene 2')).toBeNull()

        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        addSceneImage(container, 2, 'scene2.png')
        addSceneVideo(container, 2, 'scene2.mp4')
        addSceneAudio(container, 2, 'scene2.mp3')
        expect(screen.getByText(/1\/9 img · 1\/3 vid · 1\/3 aud/)).toBeTruthy()

        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        const body = postBodies[0]
        expect(body.scenes[0]).toEqual({
          prompt: 'Scene one',
          duration_seconds: 5,
          loras: null,
          continue_from_previous_frame: null,
        })
        expect(body.scenes[1].prompt).toBe('Scene two')
        expect(body.scenes[1].input_images).toHaveLength(1)
        expect(body.scenes[1].input_images[0]).toMatch(/^data:image\/png;base64,/)
        expect(body.scenes[1].input_videos).toHaveLength(1)
        expect(body.scenes[1].input_videos[0]).toMatch(/^data:video\/mp4;base64,/)
        expect(body.scenes[1].input_audios).toHaveLength(1)
        expect(body.scenes[1].input_audios[0]).toMatch(/^data:audio\/mpeg;base64,/)
        // The shared reference payload is unchanged.
        expect(body.input_images).toHaveLength(1)
        expect(body.input_videos).toEqual([])
        expect(body.input_audios).toEqual([])
      })

      it('resets a per-scene media override back to the shared references', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        addSceneImage(container, 2, 'scene2.png')
        fireEvent.click(screen.getByLabelText('Use shared media for scene 2'))
        expect(screen.queryByLabelText('Use shared media for scene 2')).toBeNull()
        expect(screen.getAllByText('Shared media')).toHaveLength(2)

        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].scenes[1]).toEqual({
          prompt: 'Scene two',
          duration_seconds: 5,
          loras: null,
          continue_from_previous_frame: null,
        })
        expect(postBodies[0].scenes[1].input_images).toBeUndefined()
      })

      it('omits the shared references from the payload when every scene overrides with its own media', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 1'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 1'))
        addSceneImage(container, 1, 'scene1.png')
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        addSceneImage(container, 2, 'scene2.png')
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() => expect(postBodies).toHaveLength(1))
        const body = postBodies[0]
        expect(body.input_images).toEqual([])
        expect(body.input_videos).toEqual([])
        expect(body.input_audios).toEqual([])
        expect(body.scenes[0].input_images).toEqual([
          `data:image/png;base64,${btoa('scene-img')}`,
        ])
        expect(body.scenes[1].input_images).toEqual([
          `data:image/png;base64,${btoa('scene-img')}`,
        ])
        expect(body.scenes[0].input_videos).toBeUndefined()
        expect(body.scenes[1].input_videos).toBeUndefined()
      })

      it('sends only the scene media kinds that differ from the shared references', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        addVideo(container)
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        addSceneImage(container, 2, 'scene2.png')
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() => expect(postBodies).toHaveLength(1))
        const body = postBodies[0]
        expect(body.input_images).toEqual([
          `data:image/png;base64,${btoa('img')}`,
        ])
        expect(body.input_videos).toEqual([
          `data:video/mp4;base64,${btoa('vid')}`,
        ])
        expect(body.input_audios).toEqual([])
        expect(body.scenes[0].input_images).toBeUndefined()
        expect(body.scenes[1].input_images).toEqual([
          `data:image/png;base64,${btoa('scene-img')}`,
        ])
        // The copied shared video matches the shared list and stays inherited.
        expect(body.scenes[1].input_videos).toBeUndefined()
        expect(body.scenes[1].input_audios).toBeUndefined()
      })

      it('rejects a combined reference payload over the encoded budget before reading files', async () => {
        h3ConfigResponse = { max_reference_total: 5, max_reference_total_bytes: 40 }
        const { container } = render(<VideoToVideoTool />)
        await waitFor(() => expect(screen.getByText('0/5 files')).toBeTruthy())
        addImage(container)
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        addSceneImage(container, 2, 'scene2.png')
        fillScenePrompts()
        const generate = screen.getByRole('button', { name: /Generate Sequence/i })
        fireEvent.click(generate)

        await waitFor(() =>
          expect(
            screen.getByText(
              /The shared and per-scene reference media together are too large/
            )
          ).toBeTruthy()
        )
        expect(postBodies).toHaveLength(0)
        // The early return runs the finally block: the lock is released and a
        // second click retries the local check instead of staying disabled.
        await waitFor(() => expect(generate.disabled).toBe(false))
        fireEvent.click(generate)
        await waitFor(() =>
          expect(
            screen.getByText(
              /The shared and per-scene reference media together are too large/
            )
          ).toBeTruthy()
        )
        expect(postBodies).toHaveLength(0)
      })

      it('blocks sequence submit when a scene override loses every visual reference', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() =>
          expect(
            screen.getByText('Scene 2 needs at least one reference image or video')
          ).toBeTruthy()
        )
        expect(postBodies).toHaveLength(0)
      })

      it('names the empty scene when some scenes have visual references and others do not', async () => {
        const { container } = render(<VideoToVideoTool />)
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 1'))
        addSceneImage(container, 1, 'scene1.png')
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fillScenePrompts()

        const generate = screen.getByRole('button', { name: /Generate Sequence/i })
        expect(generate.disabled).toBe(false)
        fireEvent.click(generate)
        await waitFor(() =>
          expect(
            screen.getByText('Scene 2 needs at least one reference image or video')
          ).toBeTruthy()
        )
        expect(postBodies).toHaveLength(0)
      })

      it('enforces per-scene reference limits in the media override controls', async () => {
        h3ConfigResponse = {
          max_reference_images: 1,
          max_reference_videos: 1,
          max_reference_audios: 1,
          max_reference_total: 2,
        }
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        await waitFor(() => expect(screen.getByText('1/2 files')).toBeTruthy())
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        expect(screen.getByLabelText('Add image to scene 2').disabled).toBe(true)
        expect(screen.getByLabelText('Add video to scene 2').disabled).toBe(false)
        addSceneVideo(container, 2, 'scene2.mp4')
        expect(screen.getByText(/1\/1 img · 1\/1 vid · 0\/1 aud/)).toBeTruthy()
        expect(screen.getByLabelText('Add video to scene 2').disabled).toBe(true)
        expect(screen.getByLabelText('Add audio to scene 2').disabled).toBe(true)
      })

      it('edits a scene prompt and regenerates that scene, then shows the new stitched result', async () => {
        const initial = completedSequence([
          { prompt: 'Scene one prompt', duration_seconds: 5 },
          { prompt: 'Scene two prompt', duration_seconds: 5 },
        ])
        const regenerated = completedSequence([
          { prompt: 'Scene one prompt', duration_seconds: 5 },
          { prompt: 'Scene two regenerated', duration_seconds: 5 },
        ])
        regenerated.result = {
          ...regenerated.result,
          url: '/user/media/r2v_sequences/h3seq-regenerated.mp4',
          signed_url: 'https://storage.example.invalid/h3seq-regenerated.mp4?sig=2',
          filename: 'h3seq-regenerated.mp4',
        }
        window.sessionStorage.setItem('oelala_h3_sequence_id', 'h3seq-test')
        sequenceStatusResponses = [jsonResponse(initial)]
        sequenceResponse = regenerated
        const { container } = render(<VideoToVideoTool />)
        addImage(container)

        await waitFor(() =>
          expect(container.querySelector('video').getAttribute('src')).toBe(
            'https://storage.example.invalid/h3seq-test.mp4?sig=1'
          )
        )
        expect(screen.getByText(/Edit a scene prompt and regenerate that scene/)).toBeTruthy()
        fireEvent.click(screen.getByRole('button', { name: 'Edit prompt for scene 2' }))
        const textarea = screen.getByLabelText('Scene 2 regenerate prompt')
        expect(textarea.value).toBe('Scene two prompt')
        fireEvent.change(textarea, { target: { value: '  Scene two regenerated  ' } })
        fireEvent.click(screen.getByRole('button', { name: 'Regenerate scene 2' }))

        await waitFor(() => expect(regenerateCalls).toHaveLength(1))
        expect(regenerateCalls[0].sceneIndex).toBe(1)
        expect(regenerateCalls[0].body.prompt).toBe('Scene two regenerated')
        expect(regenerateCalls[0].body.input_images).toHaveLength(1)
        expect(regenerateCalls[0].body.input_images[0]).toMatch(/^data:image\/png;base64,/)
        expect(regenerateCalls[0].body.input_videos).toEqual([])
        expect(regenerateCalls[0].body.input_audios).toEqual([])

        await waitFor(() =>
          expect(container.querySelector('video').getAttribute('src')).toBe(
            'https://storage.example.invalid/h3seq-regenerated.mp4?sig=2'
          )
        )
        expect(screen.getByText('Scene two regenerated')).toBeTruthy()
        expect(screen.queryByLabelText('Scene 2 regenerate prompt')).toBeNull()
        expect(screen.queryByRole('alert')).toBeNull()
      })

      it('closes the scene prompt editor on Cancel without calling regenerate', async () => {
        window.sessionStorage.setItem('oelala_h3_sequence_id', 'h3seq-test')
        sequenceResponse = completedSequence([
          { prompt: 'Scene one prompt', duration_seconds: 5 },
          { prompt: 'Scene two prompt', duration_seconds: 5 },
        ])
        const { container } = render(<VideoToVideoTool />)
        await waitFor(() => expect(container.querySelector('video')).toBeTruthy())

        fireEvent.click(screen.getByRole('button', { name: 'Edit prompt for scene 2' }))
        fireEvent.change(screen.getByLabelText('Scene 2 regenerate prompt'), {
          target: { value: 'Changed but cancelled' },
        })
        fireEvent.click(screen.getByRole('button', { name: 'Cancel editing scene 2' }))

        expect(screen.queryByLabelText('Scene 2 regenerate prompt')).toBeNull()
        expect(screen.queryByRole('button', { name: 'Regenerate scene 2' })).toBeNull()
        expect(regenerateCalls).toHaveLength(0)
        expect(container.querySelector('video').getAttribute('src')).toBe(
          'https://storage.example.invalid/h3seq-test.mp4?sig=1'
        )
      })

      it('disables scene prompt editing while a sequence is active', async () => {
        const running = completedSequence([
          { prompt: 'Scene one prompt', duration_seconds: 5 },
          { prompt: 'Scene two prompt', duration_seconds: 5 },
        ])
        running.status = 'running'
        running.result = null
        window.sessionStorage.setItem('oelala_h3_sequence_id', 'h3seq-test')
        sequenceResponse = running
        render(<VideoToVideoTool />)

        await waitFor(() =>
          expect(screen.getByRole('button', { name: 'Edit prompt for scene 1' })).toBeTruthy()
        )
        expect(screen.getByRole('button', { name: 'Edit prompt for scene 1' }).disabled).toBe(true)
        expect(screen.getByRole('button', { name: 'Edit prompt for scene 2' }).disabled).toBe(true)
        expect(screen.queryByLabelText('Scene 2 regenerate prompt')).toBeNull()
      })

      it('shows the backend error when scene regeneration is refused', async () => {
        window.sessionStorage.setItem('oelala_h3_sequence_id', 'h3seq-test')
        sequenceResponse = completedSequence([
          { prompt: 'Scene one prompt', duration_seconds: 5 },
          { prompt: 'Scene two prompt', duration_seconds: 5 },
        ])
        regenerateResponse = errorResponse(409, 'Another scene is not completed yet')
        const { container } = render(<VideoToVideoTool />)
        await waitFor(() => expect(container.querySelector('video')).toBeTruthy())
        addImage(container)

        fireEvent.click(screen.getByRole('button', { name: 'Edit prompt for scene 2' }))
        fireEvent.change(screen.getByLabelText('Scene 2 regenerate prompt'), {
          target: { value: 'Scene two retry prompt' },
        })
        fireEvent.click(screen.getByRole('button', { name: 'Regenerate scene 2' }))

        await waitFor(() =>
          expect(
            screen.getByText(/Regenerate scene failed: Another scene is not completed yet/)
          ).toBeTruthy()
        )
        expect(regenerateCalls).toHaveLength(1)
        expect(screen.getByLabelText('Scene 2 regenerate prompt')).toBeTruthy()
        expect(container.querySelector('video').getAttribute('src')).toBe(
          'https://storage.example.invalid/h3seq-test.mp4?sig=1'
        )
      })

      it('disables scene regeneration and hints when no references are loaded', async () => {
        window.sessionStorage.setItem('oelala_h3_sequence_id', 'h3seq-test')
        sequenceResponse = completedSequence([
          { prompt: 'Scene one prompt', duration_seconds: 5 },
          { prompt: 'Scene two prompt', duration_seconds: 5 },
        ])
        const { container } = render(<VideoToVideoTool />)
        await waitFor(() => expect(container.querySelector('video')).toBeTruthy())

        fireEvent.click(screen.getByRole('button', { name: 'Edit prompt for scene 2' }))
        const regenerate = screen.getByRole('button', { name: 'Regenerate scene 2' })
        expect(regenerate.disabled).toBe(true)
        expect(
          screen.getByText(/Add a reference image or video to regenerate this scene/)
        ).toBeTruthy()
        expect(regenerateCalls).toHaveLength(0)
      })

      it('regenerates a scene with its own overridden references instead of the shared set', async () => {
        const initial = completedSequence([
          { prompt: 'Scene one prompt', duration_seconds: 5 },
          { prompt: 'Scene two prompt', duration_seconds: 5 },
        ])
        window.sessionStorage.setItem('oelala_h3_sequence_id', 'h3seq-test')
        sequenceStatusResponses = [jsonResponse(initial)]
        sequenceResponse = initial
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        await waitFor(() => expect(container.querySelector('video')).toBeTruthy())

        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        addSceneImage(container, 2, 'scene2.png')
        fireEvent.click(screen.getByRole('button', { name: 'Edit prompt for scene 2' }))
        fireEvent.change(screen.getByLabelText('Scene 2 regenerate prompt'), {
          target: { value: 'Scene two regenerated' },
        })
        fireEvent.click(screen.getByRole('button', { name: 'Regenerate scene 2' }))

        await waitFor(() => expect(regenerateCalls).toHaveLength(1))
        expect(regenerateCalls[0].sceneIndex).toBe(1)
        expect(regenerateCalls[0].body.input_images).toEqual([
          `data:image/png;base64,${btoa('scene-img')}`,
        ])
        expect(regenerateCalls[0].body.input_videos).toEqual([])
        expect(regenerateCalls[0].body.input_audios).toEqual([])
      })

      it('disables scene regeneration when its own override has no visual reference', async () => {
        window.sessionStorage.setItem('oelala_h3_sequence_id', 'h3seq-test')
        sequenceResponse = completedSequence([
          { prompt: 'Scene one prompt', duration_seconds: 5 },
          { prompt: 'Scene two prompt', duration_seconds: 5 },
        ])
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        await waitFor(() => expect(container.querySelector('video')).toBeTruthy())

        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        fireEvent.click(screen.getByRole('button', { name: 'Edit prompt for scene 2' }))

        expect(screen.getByRole('button', { name: 'Regenerate scene 2' }).disabled).toBe(true)
        expect(
          screen.getByText(/Add a reference image or video to regenerate this scene/)
        ).toBeTruthy()
        expect(regenerateCalls).toHaveLength(0)
      })

      it('adds a creation picked from My Creations to the scene media override', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        pickerSelection.items = [
          { filename: 'picked.png', url: '/media/picked.png', type: 'image' },
        ]
        fireEvent.click(screen.getByLabelText('Pick media for scene 2 from My Creations'))
        expect(screen.getByText('Select reference media for scene 2')).toBeTruthy()
        fireEvent.click(screen.getByRole('button', { name: 'mock-pick-selected' }))

        await waitFor(() =>
          expect(screen.getByLabelText('Remove image 1 from scene 2')).toBeTruthy()
        )
        expect(screen.getByText(/1\/9 img · 0\/3 vid · 0\/3 aud/)).toBeTruthy()
        expect(screen.queryByText('Select reference media for scene 2')).toBeNull()

        fillScenePrompts()
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))
        await waitFor(() => expect(postBodies).toHaveLength(1))
        expect(postBodies[0].scenes[1].input_images).toEqual([
          `data:image/png;base64,${btoa('picked')}`,
        ])
      })

      it('re-resolves the target scene by id when scenes shift while picked media loads', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.click(screen.getByRole('button', { name: /Add scene/i }))
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        pickerSelection.items = [
          { filename: 'picked.png', url: '/media/picked.png', type: 'image' },
        ]
        let resolveMedia
        mediaFetchGate = new Promise((resolve) => {
          resolveMedia = resolve
        })
        fireEvent.click(screen.getByLabelText('Pick media for scene 2 from My Creations'))
        fireEvent.click(screen.getByRole('button', { name: 'mock-pick-selected' }))

        // Remove scene 1 while the picked creation loads: scene 2 (id 2) moves
        // from index 1 to index 0 and the old index would now hit scene 3.
        fireEvent.click(screen.getAllByTitle('Remove this scene')[0])
        mediaFetchGate = null
        resolveMedia({
          ok: true,
          status: 200,
          blob: async () => new Blob(['picked'], { type: 'image/png' }),
        })

        await waitFor(() =>
          expect(screen.getByLabelText('Remove image 1 from scene 1')).toBeTruthy()
        )
        expect(screen.queryByLabelText('Remove image 1 from scene 2')).toBeNull()
        expect(screen.getAllByText('Shared media')).toHaveLength(1)
      })

      it('reports picked media when its target scene is removed while the pick loads', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.click(screen.getByRole('button', { name: /Add scene/i }))
        fireEvent.click(screen.getByLabelText('Override media for scene 3'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 3'))
        pickerSelection.items = [
          { filename: 'picked.png', url: '/media/picked.png', type: 'image' },
        ]
        let resolveMedia
        mediaFetchGate = new Promise((resolve) => {
          resolveMedia = resolve
        })
        fireEvent.click(screen.getByLabelText('Pick media for scene 3 from My Creations'))
        fireEvent.click(screen.getByRole('button', { name: 'mock-pick-selected' }))

        fireEvent.click(screen.getAllByTitle('Remove this scene')[2])
        mediaFetchGate = null
        resolveMedia({
          ok: true,
          status: 200,
          blob: async () => new Blob(['picked'], { type: 'image/png' }),
        })

        await waitFor(() =>
          expect(
            screen.getByText(
              /The target scene was removed before its picked media finished loading/
            )
          ).toBeTruthy()
        )
        expect(screen.getAllByText('Shared media')).toHaveLength(2)
        expect(screen.queryByLabelText(/Remove image 1 from scene/)).toBeNull()
      })

      it('reports picked media when the target scene resets to shared references while loading', async () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 2'))
        pickerSelection.items = [
          { filename: 'picked.png', url: '/media/picked.png', type: 'image' },
        ]
        let resolveMedia
        mediaFetchGate = new Promise((resolve) => {
          resolveMedia = resolve
        })
        fireEvent.click(screen.getByLabelText('Pick media for scene 2 from My Creations'))
        fireEvent.click(screen.getByRole('button', { name: 'mock-pick-selected' }))

        fireEvent.click(screen.getByLabelText('Use shared media for scene 2'))
        mediaFetchGate = null
        resolveMedia({
          ok: true,
          status: 200,
          blob: async () => new Blob(['picked'], { type: 'image/png' }),
        })

        await waitFor(() =>
          expect(
            screen.getByText(
              /Scene 2 is using shared references again; the picked media was not added/
            )
          ).toBeTruthy()
        )
        expect(screen.getAllByText('Shared media')).toHaveLength(2)
      })

      it('keeps a per-kind rejection message when a picked batch partially fits', async () => {
        h3ConfigResponse = {
          max_reference_images: 1,
          max_reference_videos: 2,
          max_reference_audios: 2,
        }
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        await waitFor(() => expect(screen.getByText('1/12 files')).toBeTruthy())
        switchToSequence()
        fireEvent.click(screen.getByLabelText('Override media for scene 2'))
        pickerSelection.items = [
          { filename: 'picked.png', url: '/media/picked.png', type: 'image' },
          { filename: 'picked.mp4', url: '/media/picked.mp4', type: 'video' },
        ]
        fireEvent.click(screen.getByLabelText('Pick media for scene 2 from My Creations'))
        fireEvent.click(screen.getByRole('button', { name: 'mock-pick-selected' }))

        await waitFor(() =>
          expect(
            screen.getByText(/Scene 2: maximum 1 reference images/)
          ).toBeTruthy()
        )
        expect(screen.getByLabelText('Remove video 1 from scene 2')).toBeTruthy()
        expect(screen.getByText(/1\/1 img · 1\/2 vid · 0\/2 aud/)).toBeTruthy()
      })

      it('keeps a submitted scene override mapped to its scene after the editor list is shortened', async () => {
        sequenceResponse = completedSequence([
          { prompt: 'Scene one', duration_seconds: 5 },
          { prompt: 'Scene two', duration_seconds: 5 },
          { prompt: 'Scene three', duration_seconds: 5 },
        ])
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.click(screen.getByRole('button', { name: /Add scene/i }))
        fireEvent.click(screen.getByLabelText('Override media for scene 3'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 3'))
        addSceneImage(container, 3, 'scene3.png')
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 1/), {
          target: { value: 'Scene one' },
        })
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 2/), {
          target: { value: 'Scene two' },
        })
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 3/), {
          target: { value: 'Scene three' },
        })
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() => expect(container.querySelector('video')).toBeTruthy())
        expect(
          screen.queryByText(/Restored sequence: reference media is not stored with the sequence/)
        ).toBeNull()

        // Remove scene 1 from the editor after the sequence completed: scene 3's
        // override now sits at editor index 1 while its backend index is 2.
        fireEvent.click(screen.getAllByTitle('Remove this scene')[0])
        fireEvent.click(screen.getByRole('button', { name: 'Edit prompt for scene 3' }))
        fireEvent.change(screen.getByLabelText('Scene 3 regenerate prompt'), {
          target: { value: 'Scene three regenerated' },
        })
        fireEvent.click(screen.getByRole('button', { name: 'Regenerate scene 3' }))

        await waitFor(() => expect(regenerateCalls).toHaveLength(1))
        expect(regenerateCalls[0].sceneIndex).toBe(2)
        expect(regenerateCalls[0].body.input_images).toEqual([
          `data:image/png;base64,${btoa('scene-img')}`,
        ])
      })

      it('regenerates a removed editor scene with its submitted override snapshot', async () => {
        sequenceResponse = completedSequence([
          { prompt: 'Scene one', duration_seconds: 5 },
          { prompt: 'Scene two', duration_seconds: 5 },
          { prompt: 'Scene three', duration_seconds: 5 },
        ])
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()
        fireEvent.click(screen.getByRole('button', { name: /Add scene/i }))
        fireEvent.click(screen.getByLabelText('Override media for scene 3'))
        fireEvent.click(screen.getByLabelText('Remove image 1 from scene 3'))
        addSceneImage(container, 3, 'scene3.png')
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 1/), {
          target: { value: 'Scene one' },
        })
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 2/), {
          target: { value: 'Scene two' },
        })
        fireEvent.change(screen.getByPlaceholderText(/Describe scene 3/), {
          target: { value: 'Scene three' },
        })
        fireEvent.click(screen.getByRole('button', { name: /Generate Sequence/i }))

        await waitFor(() => expect(container.querySelector('video')).toBeTruthy())
        // Remove scene 3 from the editor after the sequence completed; its
        // submitted override must still drive regeneration instead of the
        // shared references.
        fireEvent.click(screen.getAllByTitle('Remove this scene')[2])
        fireEvent.click(screen.getByRole('button', { name: 'Edit prompt for scene 3' }))
        fireEvent.change(screen.getByLabelText('Scene 3 regenerate prompt'), {
          target: { value: 'Scene three regenerated' },
        })
        fireEvent.click(screen.getByRole('button', { name: 'Regenerate scene 3' }))

        await waitFor(() => expect(regenerateCalls).toHaveLength(1))
        expect(regenerateCalls[0].sceneIndex).toBe(2)
        expect(regenerateCalls[0].body.input_images).toEqual([
          `data:image/png;base64,${btoa('scene-img')}`,
        ])
      })

      it('keeps scene controls compact with icon actions and accessible tooltips', () => {
        const { container } = render(<VideoToVideoTool />)
        addImage(container)
        switchToSequence()

        expect(screen.queryByText('Override for this scene')).toBeNull()
        expect(screen.queryByText('Use default')).toBeNull()
        expect(
          screen.getByTitle(/Each scene is generated as its own H3 reference clip/)
        ).toBeTruthy()
        expect(screen.getAllByTitle(/This scene uses the shared reference images/)).toHaveLength(2)
        expect(screen.getByRole('button', { name: 'Scene continuity help' })).toBeTruthy()
        expect(screen.getByRole('button', { name: 'Scene 1 shared media help' })).toBeTruthy()
        expect(screen.getByRole('button', { name: 'Scene 1 default LoRAs help' })).toBeTruthy()
        expect(screen.getByRole('button', { name: 'Global LoRA Stack help' })).toBeTruthy()

        const overrideMedia = screen.getByLabelText('Override media for scene 1')
        expect(overrideMedia.textContent).toBe('')
        expect(overrideMedia.title).toBe(
          'Copy the shared references and override them for this scene'
        )
        expect(overrideMedia.className).toContain('compact-icon-btn')

        const overrideLoras = screen.getByLabelText('Override LoRAs for scene 1')
        expect(overrideLoras.textContent).toBe('')
        expect(overrideLoras.title).toBe('Copy the default LoRA stack for this scene')
        expect(overrideLoras.className).toContain('compact-icon-btn')

        const removeScene = screen.getByRole('button', { name: 'Remove scene 1' })
        expect(removeScene.textContent).toBe('')
        expect(removeScene.className).toContain('compact-icon-btn')
        fireEvent.click(screen.getByRole('button', { name: /Add scene/i }))
        expect(screen.getByRole('button', { name: 'Remove scene 1' }).title).toBe(
          'Remove this scene'
        )

        fireEvent.click(screen.getByLabelText('Override media for scene 1'))
        expect(screen.getByLabelText('Use shared media for scene 1').textContent).toBe('')
        expect(screen.getByLabelText('Add image to scene 1').textContent).toBe('')
        expect(screen.getByLabelText('Add image to scene 1').title).toContain(
          'Add a reference image for scene 1'
        )
        expect(
          screen.getByLabelText('Pick media for scene 1 from My Creations').textContent
        ).toBe('')
        expect(screen.getByText(/1\/9 img · 0\/3 vid · 0\/3 aud/)).toBeTruthy()

        fireEvent.click(screen.getByLabelText('Override LoRAs for scene 1'))
        expect(screen.getByText(/LoRA Stack — 0 active/)).toBeTruthy()
        const sceneLoraToggle = screen.getByLabelText('Toggle LoRAs for scene 1')
        expect(sceneLoraToggle.getAttribute('aria-expanded')).toBe('true')
        expect(sceneLoraToggle.className).toContain('compact-disclosure-btn')
        expect(sceneLoraToggle.getAttribute('aria-controls')).toMatch(/^h3-scene-loras-/)
        expect(
          document.getElementById(sceneLoraToggle.getAttribute('aria-controls'))
        ).toBeTruthy()
        fireEvent.click(sceneLoraToggle)
        expect(sceneLoraToggle.getAttribute('aria-expanded')).toBe('false')
        expect(sceneLoraToggle.getAttribute('aria-controls')).toBeNull()
        fireEvent.click(sceneLoraToggle)
        expect(sceneLoraToggle.getAttribute('aria-expanded')).toBe('true')

        const loraToggle = screen.getByRole('button', { name: /^LoRA Stack/ })
        expect(loraToggle.getAttribute('aria-expanded')).toBe('false')
        expect(loraToggle.getAttribute('aria-controls')).toBe('h3-global-lora')
        fireEvent.click(loraToggle)
        expect(loraToggle.getAttribute('aria-expanded')).toBe('true')
        expect(container.querySelector('#h3-global-lora').hidden).toBe(false)
        fireEvent.click(loraToggle)
        expect(loraToggle.getAttribute('aria-expanded')).toBe('false')
        expect(container.querySelector('#h3-global-lora').hidden).toBe(true)

        const randomSeed = screen.getByRole('button', { name: 'Random seed' })
        expect(randomSeed.textContent).toBe('')
        expect(randomSeed.title).toBe('Use a random seed (-1)')

        const localModel = screen.getByRole('button', { name: /Windows PC/i })
        expect(localModel.title).toContain('minimax-h3-local-r2v')
        expect(localModel.textContent).not.toContain('minimax-h3-local-r2v')
      })
    })
