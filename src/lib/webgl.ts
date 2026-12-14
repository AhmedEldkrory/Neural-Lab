/**
 * Capability probe for the 3D workspace.
 *
 * Three.js throws while creating its renderer when WebGL is missing (blocked by
 * policy, disabled GPU, some VMs and locked-down university lab machines). That
 * error used to unmount the whole React tree and leave a blank page, so the
 * workspace asks this first and degrades to a readable panel instead.
 */
let cached: boolean | null = null;

export function hasWebGL(): boolean {
  if (cached !== null) return cached;
  if (typeof document === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    const context =
      canvas.getContext('webgl2') ??
      canvas.getContext('webgl') ??
      canvas.getContext('experimental-webgl');
    cached = Boolean(context);
    // Browsers cap the number of live contexts, so release the probe immediately
    // and let the real renderer allocate its own.
    if (context && 'getExtension' in context) {
      context.getExtension('WEBGL_lose_context')?.loseContext();
    }
  } catch {
    cached = false;
  }
  return cached;
}
