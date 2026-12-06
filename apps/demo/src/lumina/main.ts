/**
 * Lumina demo entry. `?scene=street` (default): a wet night street lit by ~100 local lights
 * (many-lights path). `?scene=atrium`: the original sunlit atrium / neon room.
 */
const which = new URLSearchParams(location.search).get('scene') ?? 'street';
if (which === 'atrium') await import('./atrium');
else await import('./street');
export {};
