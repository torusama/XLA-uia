import {english} from './translate.js?v=20261204-dynamic-translations';

const originalText = new WeakMap();
const renderedText = new WeakMap();
const originalAttributes = new WeakMap();
const attributes = ['alt', 'title', 'aria-label', 'placeholder'];
let language = localStorage.getItem('bonescope-language') === 'vi' ? 'vi' : 'en';

function translateText(node) {
  if (!node.parentElement || node.parentElement.closest('script, style, .language-switch')) return;
  if (node.data !== renderedText.get(node)) originalText.set(node, node.data);
  const source = originalText.get(node);
  const result = language === 'en' ? english(source) : source;
  renderedText.set(node, result);
  if (node.data !== result) node.data = result;
}
function translateAttributes(element) {
  if (element.closest('.language-switch')) return;
  let saved = originalAttributes.get(element) || {};
  for (const attribute of attributes) {
    if (!element.hasAttribute(attribute)) continue;
    const current = element.getAttribute(attribute);
    if (!saved[attribute] || current !== saved[attribute].rendered) saved[attribute] = {source: current};
    const result = language === 'en' ? english(saved[attribute].source) : saved[attribute].source;
    saved[attribute].rendered = result;
    if (current !== result) element.setAttribute(attribute, result);
  }
  originalAttributes.set(element, saved);
}
function translateTree(root) {
  if (root.nodeType === Node.TEXT_NODE) return translateText(root);
  if (root.nodeType !== Node.ELEMENT_NODE) return;
  translateAttributes(root);
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    if (walker.currentNode.nodeType === Node.TEXT_NODE) translateText(walker.currentNode);
    else translateAttributes(walker.currentNode);
  }
}
function setLanguage(value) {
  language = value;
  localStorage.setItem('bonescope-language', value);
  document.documentElement.lang = value;
  document.querySelectorAll('[data-language]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.language === value));
  });
  translateTree(document.body);
  window.dispatchEvent(new CustomEvent('languagechange', {detail: value}));
}
document.querySelectorAll('[data-language]').forEach(button => {
  button.addEventListener('click', () => setLanguage(button.dataset.language));
});
setLanguage(language);
new MutationObserver(records => {
  for (const record of records) {
    if (record.type === 'characterData') translateText(record.target);
    else if (record.type === 'attributes') translateAttributes(record.target);
    else record.addedNodes.forEach(translateTree);
  }
}).observe(document.body, {subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: attributes});
