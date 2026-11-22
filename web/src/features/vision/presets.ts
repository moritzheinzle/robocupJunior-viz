/**
 * Preset file names as the server stores them (`vision_api._clean_name`): characters outside `A-Za-z0-9._ -`
 * become `_`, surrounding spaces/dots go, a trailing `.json` is dropped. Used to detect an overwrite before saving.
 */
export function cleanPresetName(name: string): string {
  let base = name.trim().replace(/[^A-Za-z0-9._ -]+/g, '_').replace(/^[ .]+|[ .]+$/g, '')
  if (base.toLowerCase().endsWith('.json')) base = base.slice(0, -5)
  return base
}
