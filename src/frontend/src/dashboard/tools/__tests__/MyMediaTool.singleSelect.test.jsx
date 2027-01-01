/** Single-select picker mode: checkbox clicks must select the item (issue #487). */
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

describe('MyMediaTool single-select picker', () => {
  beforeEach(() => {
    globalThis.IntersectionObserver = FakeIntersectionObserver
    window.localStorage.clear()
    listUnifiedMediaMock.mockReset()
    listUnifiedMediaMock.mockResolvedValue({
      media,
      stats: { videos: 0, images: 2, audio: 0 },
      source_stats: {},
    })
  })

  it('calls onSelectItem when the hover checkbox is clicked', async () => {
    const onSelectItem = vi.fn()
    const { container } = render(
      <MyMediaTool filter="image" selectionMode onSelectItem={onSelectItem} />
    )

    await screen.findByText('one.png')
    const cards = container.querySelectorAll('.thumb-card')
    fireEvent.click(cards[0].querySelector('.select-checkbox'))

    expect(onSelectItem).toHaveBeenCalledTimes(1)
    expect(onSelectItem.mock.calls[0][0].filename).toBe('one.png')
    // The picker must not fall back to the browsing multi-selection state.
    expect(cards[0].className).not.toContain('selected')
    expect(screen.queryByText('1 selected')).toBeNull()
  })

  it('selects the clicked card item, not the first card, via its checkbox', async () => {
    const onSelectItem = vi.fn()
    const { container } = render(
      <MyMediaTool filter="image" selectionMode onSelectItem={onSelectItem} />
    )

    await screen.findByText('one.png')
    const cards = container.querySelectorAll('.thumb-card')
    fireEvent.click(cards[1].querySelector('.select-checkbox'))

    expect(onSelectItem).toHaveBeenCalledTimes(1)
    expect(onSelectItem.mock.calls[0][0].filename).toBe('two.png')
  })

  it('keeps selecting on plain card clicks in single-select picker mode', async () => {
    const onSelectItem = vi.fn()
    const { container } = render(
      <MyMediaTool filter="image" selectionMode onSelectItem={onSelectItem} />
    )

    await screen.findByText('one.png')
    const cards = container.querySelectorAll('.thumb-card')
    fireEvent.click(cards[0])
    fireEvent.click(cards[1].querySelector('.select-checkbox'))

    expect(onSelectItem.mock.calls.map(([item]) => item.filename)).toEqual([
      'one.png',
      'two.png',
    ])
    expect(container.querySelector('.lightbox-overlay')).toBeNull()
  })

  it('locks the media type dropdown in single-select picker mode', async () => {
    render(<MyMediaTool filter="image" selectionMode onSelectItem={vi.fn()} />)

    await screen.findByText('one.png')
    expect(screen.getByLabelText('Media type')).toBeDisabled()
  })

  it('restores the browsing filter after leaving picker mode', async () => {
    const onSelectItem = vi.fn()
    const { rerender } = render(
      <MyMediaTool filter="all" onSelectItem={onSelectItem} />
    )

    await screen.findByText('one.png')
    expect(listUnifiedMediaMock).toHaveBeenLastCalledWith('all', 'all', {})

    rerender(<MyMediaTool filter="image" selectionMode onSelectItem={onSelectItem} />)
    await waitFor(() =>
      expect(listUnifiedMediaMock).toHaveBeenLastCalledWith('image', 'all', {})
    )
    expect(screen.getByLabelText('Media type')).toBeDisabled()

    rerender(<MyMediaTool filter="all" onSelectItem={onSelectItem} />)
    await waitFor(() =>
      expect(listUnifiedMediaMock).toHaveBeenLastCalledWith('all', 'all', {})
    )
    expect(screen.getByLabelText('Media type')).not.toBeDisabled()
  })

  it('keeps browsing checkbox multi-selection and card lightbox intact', async () => {
    const { container } = render(<MyMediaTool filter="image" />)

    await screen.findByText('one.png')
    const cards = container.querySelectorAll('.thumb-card')
    fireEvent.click(cards[0].querySelector('.select-checkbox'))

    expect(cards[0].className).toContain('selected')
    expect(screen.getByText('1 selected')).toBeTruthy()
    expect(container.querySelector('.lightbox-overlay')).toBeNull()
    expect(screen.getByLabelText('Media type')).not.toBeDisabled()

    fireEvent.click(cards[1])
    expect(container.querySelector('.lightbox-overlay')).toBeTruthy()
    // Browsing selection stays intact while the lightbox is open.
    expect(screen.getByText('1 selected')).toBeTruthy()
  })

  it('keeps multiPick checkbox toggling intact', async () => {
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
    fireEvent.click(cards[1].querySelector('.select-checkbox'))

    expect(cards[1].className).toContain('selected')
    expect(screen.getByText('1 selected')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Add selected' }))

    expect(onSelectItems).toHaveBeenCalledTimes(1)
    expect(onSelectItems.mock.calls[0][0].map((item) => item.filename)).toEqual([
      'two.png',
    ])
  })
})
