import assert from 'node:assert/strict';
import {english} from '../demo/frontend/translate.js';

assert.equal(english('560 / 561 ảnh đạt · 279 có u · 281 bình thường'),
  '560 / 561 images verified · 279 tumor · 281 normal');
assert.equal(english('Chạy · 560 ảnh'), 'Run · 560 images');
assert.equal(english('Đang so sánh · 9 / 560 ảnh'), 'Comparing · 9 / 560 images');
assert.equal(english('Ảnh 1 / 280 · Có u'), 'Image 1 / 280 · Tumors');
assert.equal(english('Xong'), 'Done');
assert.equal(english('Chưa có ảnh'), 'No image yet');
