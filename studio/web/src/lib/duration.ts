import type { TFunction } from 'i18next'

/** Seconds as a short human duration, in the language of the interface. Deliberately coarse:
 *  an estimate that prints "2h 14m 07s" pretends to a precision it does not have. */
export function formatDuration(seconds: number, t: TFunction): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return '—'
  if (seconds < 60) return t('train.durS', { s: Math.round(seconds) })
  const minutes = Math.round(seconds / 60)
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  if (h === 0) return t('train.durM', { m })
  return m > 0 ? t('train.durHM', { h, m }) : t('train.durH', { h })
}
