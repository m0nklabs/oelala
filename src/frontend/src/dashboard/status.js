export function describeHealth(health) {
  const backendConnected = health?.status === 'healthy'
  const comfyuiAvailable = health?.comfyui_available === true
  return {
    backendConnected,
    backendLabel: backendConnected ? 'Connected' : 'Disconnected',
    backendTitle: health?.version
      ? `Backend v${health.version}`
      : backendConnected
        ? 'Backend reachable'
        : 'Backend unreachable',
    comfyuiAvailable,
    comfyuiLabel: comfyuiAvailable ? 'ComfyUI' : 'ComfyUI offline',
    comfyuiTitle: comfyuiAvailable
      ? 'ComfyUI available'
      : 'ComfyUI offline; backend and media are still available',
  }
}
