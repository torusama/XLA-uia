export const MODELS = {
  vit_detail: {name: 'ViT-Detail', color: '#137e75', description: 'ViT-B/16 với nhánh CNN đa tỉ lệ để bổ sung chi tiết cho mask.'},
  vit_linear: {name: 'ViT Linear', color: '#2563eb', description: 'ViT-B/16 với decoder tuyến tính trên patch token và nội suy bilinear.'},
  efficientvit: {name: 'EfficientViT', color: '#c8773e', description: 'EfficientViT-Seg-B1 phân vùng u trên ảnh X-quang.'},
};

export const MODEL_IDS = Object.keys(MODELS);

export function historyModelId(row) {
  return row.model === 'vit' && row.config?.architecture === 'DetailViT' ? 'vit_detail' : row.model;
}

export const LEGACY_VIT = {name: 'ViT (lịch sử)', color: '#64748b'};
