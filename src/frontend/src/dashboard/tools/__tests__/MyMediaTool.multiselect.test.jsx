/** Multi-select picker mode for H3 reference inputs. */
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'

const { listUnifiedMediaMock } = vi.hoisted(() => ({
  listUnifiedMediaMock: vi.fn(),
}))

vi.mock('../../../api', () => ({
  listUnifiedMedia: listUnifiedMediaMock,
  deleteUserMedia: vi.fn(),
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
})
