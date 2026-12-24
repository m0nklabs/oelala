export function describeHealth(health) {
  const backendConnected = health?.status === 'healthy'
  const comfyuiAvailable = backendConnected && health?.comfyui_available === true
  return {
    backendConnected,
    backendLabel: backendConnected ? 'Connected' : 'Disconnected',
    backendTitle: health?.version
      ? `Backend v${health.version}`
      : backendConnected
        ? 'Backend reachable'
        : 'Backend unreachable',
    comfyuiAvailable,
    comfyuiLabel: !backendConnected
      ? 'ComfyUI unknown'
      : comfyuiAvailable
        ? 'ComfyUI'
        : 'ComfyUI offline',
    comfyuiTitle: !backendConnected
      ? 'ComfyUI status unavailable (backend unreachable)'
      : comfyuiAvailable
        ? 'ComfyUI available'
        : 'ComfyUI offline; backend and media are still available',
  }
}
