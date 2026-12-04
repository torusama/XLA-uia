import translations from './translations.js?v=20261204-dynamic-translations';

// Complete sentences take precedence over fragments embedded in live values.
const phrases = Object.entries(translations).sort((a, b) => b[0].length - a[0].length);
export function english(value) {
  const trimmed = value.trim();
  if (translations[trimmed]) return value.replace(trimmed, translations[trimmed]);
  const selection = trimmed.match(/^(\d+)\s*\/\s*(\d+) ảnh đạt · (\d+) có u · (\d+) bình thường$/);
  if (selection) {
    const [, included, total, tumor, normal] = selection;
    return value.replace(trimmed, `${included} / ${total} images verified · ${tumor} tumor · ${normal} normal`);
  }
  let result = value.replace(/(?<=\d)\s+ảnh(?=\s|$|[·/])/gu, ' images')
    .replace(/(?<=\d)\s+lượt(?=\s|$|[·/])/gu, ' runs');
  for (const [source, target] of phrases) {
    if (source.length >= 4 && result.includes(source)) result = result.replaceAll(source, target);
  }
  return result.replace(/^Ảnh (?=\d)/, 'Image ').replace(/^Lượt (?=\d)/, 'Run ');
}
