/** Multi-select picker mode for H3 reference inputs. */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'

const { listUnifiedMediaMock } = vi.hoisted(() => ({
  listUnifiedMediaMock: vi.fn(),
}))

vi.mock('../../../api', () => ({
  listUnifiedMedia: listUnifiedMediaMock,
  deleteUserMedia: vi.fn(),
  uploadUserMedia: vi.fn(),
  apiFetch: vi.fn().mockResolvedValue({ ok: true, json: async () => ({}) }),
}))
vi.mock('../../../contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'user-1' }, isAdmin: false }),
}))
vi.mock('../../../components/PublishModal', () => ({ default: () => null }))
vi.mock('../../../components/AutoPlayVideo', () => ({ default: () => null }))
vi.mock('../../../config', () => ({
  BACKEND_BASE: '',
  getMediaUrl: (url) => url,
}))

import MyMediaTool from '../MyMediaTool'

const media = [
  {
    filename: 'one.png',
    name: 'one.png',
    type: 'image',
    size: 100,
    mtime: 2,
    url: '/media/one.png',
    source: 'storage',
  },
  {
    filename: 'two.png',
    name: 'two.png',
    type: 'image',
    size: 200,
    mtime: 1,
    url: '/media/two.png',
    source: 'storage',
  },
]

class FakeIntersectionObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
}

describe('MyMediaTool multi-select picker', () => {
  beforeEach(() => {
    globalThis.IntersectionObserver = FakeIntersectionObserver
    window.localStorage.removeItem('oelala_media_type_filter')
    listUnifiedMediaMock.mockReset()
    listUnifiedMediaMock.mockResolvedValue({
      media,
      stats: { videos: 0, images: 2, audio: 0 },
      source_stats: {},
    })
  })

  it('adds all selected items via the Add selected action', async () => {
    const onSelectItems = vi.fn()
    const { container } = render(
      <MyMediaTool
        filter="image"
        selectionMode
        multiSelect
        onSelectItems={onSelectItems}
      />
    )

    await screen.findByText('one.png')
    const cards = container.querySelectorAll('.thumb-card')
    expect(cards).toHaveLength(2)

    fireEvent.click(cards[0])
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(cards[1])
    expect(screen.getByText('2 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))

    await waitFor(() => expect(onSelectItems).toHaveBeenCalledTimes(1))
    expect(onSelectItems.mock.calls[0][0]).toHaveLength(2)
    expect(onSelectItems.mock.calls[0][0].map((item) => item.filename)).toEqual([
      'one.png',
      'two.png',
    ])
  })

  it('lists all media kinds when the scene picker opens with filter="all"', async () => {
    listUnifiedMediaMock.mockResolvedValue({
      media: [
        ...media,
        {
          filename: 'clip.mp4',
          name: 'clip.mp4',
          type: 'video',
          size: 300,
          mtime: 3,
          url: '/media/clip.mp4',
          source: 'storage',
        },
        {
          filename: 'sound.mp3',
          name: 'sound.mp3',
          type: 'audio',
          size: 400,
          mtime: 4,
          url: '/media/sound.mp3',
          source: 'storage',
        },
      ],
      stats: { videos: 1, images: 2, audio: 1 },
      source_stats: {},
    })
    const onSelectItems = vi.fn()
    const { container } = render(
      <MyMediaTool
        filter="all"
        selectionMode
        multiSelect
        onSelectItems={onSelectItems}
      />
    )

    await screen.findByText('one.png')
    expect(listUnifiedMediaMock.mock.calls[0][0]).toBe('all')
    expect(container.querySelectorAll('.thumb-card')).toHaveLength(4)
    expect(screen.getByText('clip.mp4')).toBeTruthy()
    expect(screen.getByText('sound.mp3')).toBeTruthy()
  })

  it('lets an explicit filter prop win over the stored media type preference', async () => {
    window.localStorage.setItem('oelala_media_type_filter', 'video')
    const onSelectItems = vi.fn()
    render(
      <MyMediaTool
        filter="all"
        selectionMode
        multiSelect
        onSelectItems={onSelectItems}
      />
    )

    await screen.findByText('one.png')
    expect(listUnifiedMediaMock.mock.calls[0][0]).toBe('all')
  })

  it('restores the stored media type when no filter prop is passed', async () => {
    window.localStorage.setItem('oelala_media_type_filter', 'video')
    render(<MyMediaTool />)

    await screen.findByText('one.png')
    expect(listUnifiedMediaMock.mock.calls[0][0]).toBe('video')
  })

  it('keeps single-select pickers calling onSelectItem immediately', async () => {
    const onSelectItem = vi.fn()
    const { container } = render(
      <MyMediaTool filter="image" selectionMode onSelectItem={onSelectItem} />
    )

    await screen.findByText('one.png')
    fireEvent.click(container.querySelector('.thumb-card'))

    expect(onSelectItem).toHaveBeenCalledTimes(1)
    expect(onSelectItem.mock.calls[0][0].filename).toBe('one.png')
    expect(screen.queryByRole('button', { name: 'Add selected' })).toBeNull()
  })

  it('passes only the remaining item when one of two is deselected', async () => {
    const onSelectItems = vi.fn()
    const { container } = render(
      <MyMediaTool
        filter="image"
        selectionMode
        multiSelect
        onSelectItems={onSelectItems}
      />
    )

    await screen.findByText('one.png')
    const cards = container.querySelectorAll('.thumb-card')
    fireEvent.click(cards[0])
    fireEvent.click(cards[1])
    expect(screen.getByText('2 selected')).toBeTruthy()
    fireEvent.click(cards[0])
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))

    expect(onSelectItems).toHaveBeenCalledTimes(1)
    expect(onSelectItems.mock.calls[0][0].map((item) => item.filename)).toEqual([
      'two.png',
    ])
  })

  it('clears the multi-select selection', async () => {
    const onSelectItems = vi.fn()
    const { container } = render(
      <MyMediaTool
        filter="image"
        selectionMode
        multiSelect
        onSelectItems={onSelectItems}
      />
    )

    await screen.findByText('one.png')
    fireEvent.click(container.querySelectorAll('.thumb-card')[0])
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Clear' }))

    expect(screen.queryByText('1 selected')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Add selected' })).toBeNull()
  })

  it('selects only the visible filtered items with Select All', async () => {
    const onSelectItems = vi.fn()
    const { container } = render(
      <MyMediaTool
        filter="image"
        selectionMode
        multiSelect
        onSelectItems={onSelectItems}
      />
    )

    await screen.findByText('one.png')
    fireEvent.change(screen.getByPlaceholderText('Search filename or prompt...'), {
      target: { value: 'two' },
    })
    await waitFor(() => expect(screen.queryByText('one.png')).toBeNull())
    expect(container.querySelectorAll('.thumb-card')).toHaveLength(1)

    fireEvent.click(container.querySelectorAll('.thumb-card')[0])
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Select All' }))
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))

    expect(onSelectItems).toHaveBeenCalledTimes(1)
    expect(onSelectItems.mock.calls[0][0].map((item) => item.filename)).toEqual([
      'two.png',
    ])
  })

  it('Select All grows the selection to every visible card', async () => {
    const onSelectItems = vi.fn()
    const { container } = render(
      <MyMediaTool
        filter="image"
        selectionMode
        multiSelect
        onSelectItems={onSelectItems}
      />
    )

    await screen.findByText('one.png')
    expect(screen.getByLabelText('Media type')).toBeDisabled()
    const cards = container.querySelectorAll('.thumb-card')
    expect(cards).toHaveLength(2)
    fireEvent.click(cards[0])
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Select All' }))
    expect(screen.getByText('2 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))

    expect(onSelectItems).toHaveBeenCalledTimes(1)
    expect(onSelectItems.mock.calls[0][0].map((item) => item.filename)).toEqual([
      'one.png',
      'two.png',
    ])
  })

  it('keeps selections keyed by media identity across search changes', async () => {
    const onSelectItems = vi.fn()
    const { container } = render(
      <MyMediaTool
        filter="image"
        selectionMode
        multiSelect
        onSelectItems={onSelectItems}
      />
    )

    await screen.findByText('one.png')
    fireEvent.click(container.querySelectorAll('.thumb-card')[0])
    expect(screen.getByText('1 selected')).toBeTruthy()

    fireEvent.change(screen.getByPlaceholderText('Search filename or prompt...'), {
      target: { value: 'two' },
    })
    await waitFor(() => expect(screen.queryByText('one.png')).toBeNull())
    expect(container.querySelectorAll('.thumb-card')).toHaveLength(1)
    fireEvent.click(container.querySelectorAll('.thumb-card')[0])
    expect(screen.getByText('2 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))

    expect(onSelectItems).toHaveBeenCalledTimes(1)
    expect(onSelectItems.mock.calls[0][0].map((item) => item.filename)).toEqual([
      'one.png',
      'two.png',
    ])
  })
})
